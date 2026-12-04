import os
import math
from datetime import date
from dataclasses import dataclass
from typing import Optional
import dask
import dask.array as da
import xarray as xr
import numpy as np
from numpydoc_decorator import doc  # type: ignore
from Bio import bgzf  # type: ignore

from .snp_data import AnophelesSnpData
from . import base_params
from . import plink_params
from . import vcf_params
from ..util import _check_types, _parse_multi_region


@dataclass
class VariantChunkData:
    gq_chunk: Optional[np.ndarray]
    ad_chunk: Optional[np.ndarray]
    mq_chunk: Optional[np.ndarray]
    gt_chunk: np.ndarray
    pos_chunk: np.ndarray
    contig_chunk: np.ndarray
    allele_chunk: np.ndarray


# Supported FORMAT fields, the fixed order in which their values are
# always written per sample , and their VCF header definitions.
_VALID_FIELDS = {"GT", "GQ", "AD", "MQ"}
_FIELD_ORDER = ("GT", "GQ", "AD", "MQ")
_FORMAT_HEADERS = {
    "GT": '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    "GQ": '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">',
    "AD": '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele Depth">',
    # N.B., "MQ" is a reserved FORMAT key in the VCF specification,
    # fixed there as Integer, even though the underlying.data is a float
    #  so values are rounded tothe nearest integer
    "MQ": '##FORMAT=<ID=MQ,Number=1,Type=Integer,Description="Mapping Quality">',
}
_HEADER_COLUMNS = (
    "#CHROM",
    "POS",
    "ID",
    "REF",
    "ALT",
    "QUAL",
    "FILTER",
    "INFO",
    "FORMAT",
)


def _format_int(value) -> str:
    # Negative values are missing data.
    return "." if value < 0 else str(int(value))


class SnpVcfExporter(
    AnophelesSnpData,
):
    def __init__(
        self,
        **kwargs,
    ):
        # N.B., this class is designed to work cooperatively, and
        # so it's important that any remaining parameters are passed
        # to the superclass constructor.
        super().__init__(**kwargs)

    @_check_types
    @doc(
        summary="""
            Extract SNP calls for sample and export to Variant Call Format (VCF).
        """,
        extended_summary="""
            This function writes SNP calls to a VCF file. Data is written
            in chunks to avoid loading the entire genotype matrix into
            memory. Output is BGZF-compressed; the `output_path` must end
            with `.vcf.gz`. No index is created, so the output is intended
            to be small enough to load in full (e.g. by IGV).

            The current use case for this functionality is generating a
            single-sample VCF for IGV, so only ``sample_id`` is supported.
            If you need to export multiple samples, call this function once per sample.
        """,
        returns="""
        Path to the VCF output file.
        """,
    )
    def snp_calls_to_vcf(
        self,
        output_path: vcf_params.vcf_output_path,
        region: base_params.regions,
        sample_id: base_params.sample_id,
        site_mask: Optional[base_params.site_mask] = None,
        max_region_size: vcf_params.vcf_max_region_size = 1_000_000,
        include_missing: vcf_params.vcf_include_missing = False,
        inline_array: base_params.inline_array = base_params.inline_array_default,
        chunks: base_params.chunks = base_params.native_chunks,
        overwrite: plink_params.overwrite = False,
        fields: vcf_params.vcf_fields = ("GT",),
    ) -> str:
        debug = self._log.debug
        if not output_path.endswith(".vcf.gz"):
            raise ValueError(
                "output_path must end with .vcf.gz: output is BGZF-compressed."
            )

        debug("Fetching and validating user specified fields and region")
        # Validate fields parameter.
        fields = tuple(fields)
        unknown = set(fields) - _VALID_FIELDS
        if unknown:
            raise ValueError(
                f"Unknown FORMAT fields: {unknown}. "
                f"Valid fields are: {sorted(_VALID_FIELDS)}"
            )
        if "GT" not in fields:
            raise ValueError("GT must be included in fields.")
        # IGV loads the whole (unindexed) VCF into the browser, so cap the
        # total region size.
        region_size = sum(
            self.genome_sequence(region=r).shape[0]
            for r in _parse_multi_region(self, region)
        )
        if max_region_size is not None and region_size > max_region_size:
            raise ValueError(
                f"region {region!r} spans {region_size:,} bp, more than "
                f"max_region_size ({max_region_size:,} bp). Use a smaller region, "
                'e.g. "2R:2,400,000-2,500,000", or set max_region_size=None.'
            )

        # Canonicalise the field order to _FIELD_ORDER
        # re order to match _FIELD_ORDER if user has not provided in order
        fields = tuple(f for f in _FIELD_ORDER if f in fields)

        debug("Fields and region validated")

        if os.path.exists(output_path) and not overwrite:
            raise ValueError(
                f"output_path {output_path!r} already exists. Use overwrite=True to overwrite"
            )

        debug("Fetching SNP calls for sample and region")
        ds = self.snp_calls(
            region=region,
            sample_query=f"sample_id == '{sample_id}'",
            site_mask=site_mask,
            inline_array=inline_array,
            chunks=chunks,
        )

        contigs = ds.attrs.get("contigs", self.contigs)

        # Determine which extra fields to include.
        include_gq = "GQ" in fields
        include_ad = "AD" in fields
        include_mq = "MQ" in fields
        format_str = ":".join(fields)

        header_lines = [
            "##fileformat=VCFv4.3",
            '##FILTER=<ID=PASS,Description="All filters passed">',
            f"##fileDate={date.today().strftime('%Y%m%d')}",
            "##source=malariagen_data",
        ]
        header_lines += [f"##contig=<ID={contig}>" for contig in contigs]
        header_lines += [_FORMAT_HEADERS[field] for field in fields]
        header_lines.append("\t".join(_HEADER_COLUMNS + (sample_id,)))

        # BGZF is valid gzip, and is the block-compressed variant that
        # genomics tools (e.g. IGV, bcftools) expect for .vcf.gz files.
        with bgzf.BgzfWriter(output_path, "wb") as f:
            f.write(("\n".join(header_lines) + "\n").encode())

            # Extract dask arrays.
            gt_data = ds["call_genotype"].data
            pos_data = ds["variant_position"].data
            contig_data = ds["variant_contig"].data
            allele_data = ds["variant_allele"].data

            # if gq, ad, or mq to be included, get corresponding arrays
            optional_arrays = self._get_optional_data(
                include_gq, include_ad, include_mq, ds
            )

            chunk_sizes = gt_data.chunks[0]
            offsets = np.cumsum((0,) + chunk_sizes)
            # Write records in chunks.
            with self._spinner(f"Write VCF ({ds.sizes['variants']} variants)"):
                for ci in range(len(chunk_sizes)):
                    variant_chunk_data = self._get_chunks(
                        ci,
                        offsets,
                        gt_data,
                        pos_data,
                        contig_data,
                        allele_data,
                        optional_arrays,
                    )
                    debug(f"Preparing VCF lines for current chunk {ci}")
                    lines = []
                    gt_chunk_array = variant_chunk_data.gt_chunk[:, 0, :]
                    # sites where sample has alt allele
                    has_alt = (gt_chunk_array > 0).any(axis=1)
                    # sites where sample has missing call
                    has_missing = (gt_chunk_array < 0).any(axis=1)
                    if include_missing:
                        keep = has_alt | has_missing
                    else:
                        # drop partial calls such as 1/. as well as fully missing calls
                        keep = has_alt & ~has_missing
                    for genotype_chunk_index in np.nonzero(keep)[0]:
                        genotype_data = variant_chunk_data.gt_chunk[
                            genotype_chunk_index, 0
                        ]
                        chrom = contigs[
                            variant_chunk_data.contig_chunk[genotype_chunk_index]
                        ]
                        pos = int(variant_chunk_data.pos_chunk[genotype_chunk_index])
                        alleles = variant_chunk_data.allele_chunk[genotype_chunk_index]
                        ref = (
                            alleles[0].decode()
                            if hasattr(alleles[0], "decode")
                            else str(alleles[0])
                        )
                        alt_alleles = []
                        for a in alleles[1:]:
                            s = a.decode() if hasattr(a, "decode") else str(a)
                            if s:
                                alt_alleles.append(s)
                        # If call missing at this site
                        # if include_missing:
                        #     if np.all(genotype_data < 0):
                        #         gt_string = "/".join("." for _ in genotype_data)
                        #     elif genotype_data[0] < 0:
                        #         gt_string = f"./{int(genotype_data[1])}"
                        #     elif genotype_data[1] < 0:
                        #         gt_string = f"{int(genotype_data[0])}/."
                        #     else:
                        #         gt_string = "/".join(
                        #             str(int(allele)) for allele in genotype_data
                        #         )
                        # else:
                        #     gt_string = "/".join(
                        #         str(int(allele)) for allele in genotype_data
                        #     )
                        # use conditional assignment instead of multiple conditionals for missingnessß
                        gt_string = "/".join(
                            "." if a < 0 else str(int(a)) for a in genotype_data
                        )
                        sample_values = [gt_string]
                        # GQ.
                        if include_gq:
                            if variant_chunk_data.gq_chunk is not None:
                                sample_values.append(
                                    _format_int(
                                        variant_chunk_data.gq_chunk[
                                            genotype_chunk_index, 0
                                        ]
                                    )
                                )
                            else:
                                sample_values.append(".")
                        # AD.
                        if include_ad:
                            if variant_chunk_data.ad_chunk is not None:
                                ad_values = variant_chunk_data.ad_chunk[
                                    genotype_chunk_index, 0
                                ]
                                sample_values.append(
                                    ",".join(_format_int(value) for value in ad_values)
                                )
                            else:
                                sample_values.append(".")
                        # MQ. Spec differs (Integer) differs from format needed for bcftools etc
                        if include_mq:
                            if variant_chunk_data.mq_chunk is not None:
                                value = variant_chunk_data.mq_chunk[
                                    genotype_chunk_index, 0
                                ]
                                sample_values.append(
                                    "."
                                    if math.isnan(value) or value < 0
                                    else str(round(float(value)))
                                )
                            else:
                                sample_values.append(".")

                        record = (
                            str(chrom),
                            str(pos),
                            ".",
                            ref,
                            ",".join(alt_alleles) or ".",
                            ".",
                            ".",
                            ".",
                            format_str,
                            ":".join(sample_values),
                        )
                        lines.append("\t".join(record) + "\n")
                    f.write("".join(lines).encode())

        return output_path

    def _get_chunks(
        self,
        ci: int,
        offsets: np.ndarray,
        gt_data: da.Array,
        pos_data: da.Array,
        contig_data: da.Array,
        allele_data: da.Array,
        optional_arrays: dict[str, da.Array],
    ) -> VariantChunkData:
        start = offsets[ci]
        stop = offsets[ci + 1]

        # Fetch the required arrays for this chunk in a
        # single batched call, rather than one .compute()
        # call per array.
        gt_chunk, pos_chunk, contig_chunk, allele_chunk = dask.compute(
            gt_data[start:stop],
            pos_data[start:stop],
            contig_data[start:stop],
            allele_data[start:stop],
        )
        # Fetch requested optional fields for this chunk
        # as a single batched call. If any of them fail
        # to load, fall back to "." for all requested
        # optional fields in this chunk
        gq_chunk = None
        ad_chunk = None
        mq_chunk = None
        if optional_arrays:
            try:
                computed = dask.compute(
                    *(arr[start:stop] for arr in optional_arrays.values())
                )
                optional_chunks = dict(zip(optional_arrays.keys(), computed))
                gq_chunk = optional_chunks.get("GQ")
                ad_chunk = optional_chunks.get("AD")
                mq_chunk = optional_chunks.get("MQ")
            except (FileNotFoundError, KeyError):
                pass
        chunk_output = VariantChunkData(
            gt_chunk=gt_chunk,
            pos_chunk=pos_chunk,
            contig_chunk=contig_chunk,
            allele_chunk=allele_chunk,
            gq_chunk=gq_chunk,
            ad_chunk=ad_chunk,
            mq_chunk=mq_chunk,
        )
        return chunk_output

    def _get_optional_data(
        self, include_gq: bool, include_ad: bool, include_mq: bool, ds: xr.Dataset
    ) -> dict[str, da.Array]:
        # Optional field arrays — may not exist in all datasets.
        # If present, set them
        gq_data = None
        ad_data = None
        mq_data = None
        optional_arrays = {}
        if include_gq:
            try:
                gq_data = ds["call_GQ"].data
                optional_arrays["GQ"] = gq_data
            except KeyError:
                pass
        if include_ad:
            try:
                ad_data = ds["call_AD"].data
                optional_arrays["AD"] = ad_data
            except KeyError:
                pass
        if include_mq:
            try:
                mq_data = ds["call_MQ"].data
                optional_arrays["MQ"] = mq_data
            except KeyError:
                pass
        return optional_arrays
