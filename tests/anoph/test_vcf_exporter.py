import gzip
import os
import random
import shutil
import subprocess

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from Bio import bgzf  # type: ignore
from pytest_cases import parametrize_with_cases

from malariagen_data import af1 as _af1
from malariagen_data import ag3 as _ag3

from malariagen_data.anoph.to_vcf import SnpVcfExporter


@pytest.fixture
def ag3_sim_api(ag3_sim_fixture):
    return SnpVcfExporter(
        url=ag3_sim_fixture.url,
        public_url=ag3_sim_fixture.url,
        config_path=_ag3.CONFIG_PATH,
        major_version_number=_ag3.MAJOR_VERSION_NUMBER,
        major_version_path=_ag3.MAJOR_VERSION_PATH,
        pre=True,
        aim_metadata_dtype={
            "aim_species_fraction_arab": "float64",
            "aim_species_fraction_colu": "float64",
            "aim_species_fraction_colu_no2l": "float64",
            "aim_species_gambcolu_arabiensis": object,
            "aim_species_gambiae_coluzzii": object,
            "aim_species": object,
        },
        gff_gene_type="gene",
        gff_gene_name_attribute="Name",
        gff_default_attributes=("ID", "Parent", "Name", "description"),
        default_site_mask="gamb_colu_arab",
        results_cache=ag3_sim_fixture.results_cache_path.as_posix(),
        taxon_colors=_ag3.TAXON_COLORS,
        virtual_contigs=_ag3.VIRTUAL_CONTIGS,
    )


@pytest.fixture
def af1_sim_api(af1_sim_fixture):
    return SnpVcfExporter(
        url=af1_sim_fixture.url,
        public_url=af1_sim_fixture.url,
        config_path=_af1.CONFIG_PATH,
        major_version_number=_af1.MAJOR_VERSION_NUMBER,
        major_version_path=_af1.MAJOR_VERSION_PATH,
        pre=False,
        gff_gene_type="protein_coding_gene",
        gff_gene_name_attribute="Note",
        gff_default_attributes=("ID", "Parent", "Note", "description"),
        default_site_mask="funestus",
        results_cache=af1_sim_fixture.results_cache_path.as_posix(),
        taxon_colors=_af1.TAXON_COLORS,
    )


def case_ag3_sim(ag3_sim_fixture, ag3_sim_api):
    return ag3_sim_fixture, ag3_sim_api


def case_af1_sim(af1_sim_fixture, af1_sim_api):
    return af1_sim_fixture, af1_sim_api


def _pick_single_sample_query(api: SnpVcfExporter, sample_sets):
    """Pick one sample from the given sample sets and build a
    `sample_query` that scopes a VCF export down to just that sample,
    which is the only supported usage of `snp_calls_to_vcf()` (it is
    used to generate a single-sample VCF for IGV)."""
    df_samples = api.sample_metadata(sample_sets=sample_sets)
    sample_id = str(df_samples["sample_id"].iloc[0])
    sample_query = f"sample_id == '{sample_id}'"
    return sample_id, sample_query


def _synthetic_snp_calls(sample, contig, call_genotype, positions):
    """Build a small single-sample SNP calls dataset, with REF "A" and
    ALT "C,T,G" at every site and no GQ, AD or MQ arrays."""
    n_variants = len(positions)
    variant_allele = np.array(
        [[b"A", b"C", b"T", b"G"]] * n_variants,
        dtype="S1",
    )
    return xr.Dataset(
        data_vars={
            "call_genotype": (
                ["variants", "samples", "ploidy"],
                da.from_array(call_genotype, chunks=(n_variants, 1, 2)),
            ),
            "variant_allele": (
                ["variants", "alleles"],
                da.from_array(variant_allele, chunks=(n_variants, 4)),
            ),
        },
        coords={
            "variant_position": (
                "variants",
                da.from_array(np.array(positions), chunks=n_variants),
            ),
            "variant_contig": (
                "variants",
                da.from_array(np.zeros(n_variants, dtype="u1"), chunks=n_variants),
            ),
            "sample_id": ("samples", np.array([sample])),
        },
        attrs={"contigs": (contig,)},
    )


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter(fixture, api: SnpVcfExporter, tmp_path):
    region = random.choice(api.contigs)
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = random.sample(all_sample_sets, min(2, len(all_sample_sets)))
    site_mask = random.choice((None,) + api.site_mask_ids)
    sample_id, sample_query = _pick_single_sample_query(api, sample_sets)

    data_params = dict(
        region=region,
        sample_query=sample_query,
        site_mask=site_mask,
    )

    ds = api.snp_calls(**data_params)
    sample_ids = ds["sample_id"].values

    # By default, only sites where the sample carries an alt allele are
    # written; hom-ref and fully missing calls are skipped.
    gt = ds["call_genotype"].values[:, 0, :]
    has_alt = (gt > 0).any(axis=1)
    expected_positions = sorted(ds["variant_position"].values[has_alt].tolist())

    # snp_calls_to_vcf() only supports exporting a single sample at a
    # time (its only current use case is generating a per-sample VCF
    # for IGV), so sample_query must narrow the dataset down to one
    # sample.
    assert list(sample_ids) == [sample_id]
    data_params_vcf = dict(
        region=region,
        sample_id=sample_id,
        site_mask=site_mask,
    )

    output_path = str(tmp_path / "test.vcf.gz")
    api.snp_calls_to_vcf(output_path=output_path, **data_params_vcf)

    assert os.path.exists(output_path)

    with gzip.open(output_path, "rt") as f:
        lines = f.readlines()

    header_lines = [line for line in lines if line.startswith("##")]
    column_line = [line for line in lines if line.startswith("#CHROM")]
    data_lines = [line for line in lines if not line.startswith("#")]

    # Valid VCF header.
    assert header_lines[0].strip() == "##fileformat=VCFv4.3"
    assert len(column_line) == 1

    # Sample IDs match.
    col_fields = column_line[0].strip().split("\t")
    vcf_samples = col_fields[9:]
    assert list(vcf_samples) == list(sample_ids)

    # Positions match the non-homozygous-reference sites.
    vcf_positions = sorted([int(line.split("\t")[1]) for line in data_lines])
    assert vcf_positions == expected_positions

    # Allele values are clean strings, not byte-string representations.
    for line in data_lines:
        fields = line.split("\t")
        ref, alt = fields[3], fields[4]
        assert (
            "b'" not in ref and "b'" not in alt
        ), f"byte-string repr in REF/ALT: REF={ref!r} ALT={alt!r}"


@pytest.mark.parametrize("include_missing", [False, True])
@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_excludes_hom_ref(
    fixture, api: SnpVcfExporter, tmp_path, include_missing
):
    # Homozygous reference (0/0) sites are never written. Sites with any
    # missing allele are written only if include_missing=True
    region = random.choice(api.contigs)
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = random.sample(all_sample_sets, min(2, len(all_sample_sets)))
    site_mask = random.choice((None,) + api.site_mask_ids)
    sample_id, sample_query = _pick_single_sample_query(api, sample_sets)

    data_params = dict(
        region=region,
        sample_query=sample_query,
        site_mask=site_mask,
    )

    # Work out the expected GT strings directly from the dataset,
    # independently of snp_calls_to_vcf.
    ds = api.snp_calls(**data_params)
    gt = ds["call_genotype"].values[:, 0, :]  # (variants, ploidy)
    has_alt = (gt > 0).any(axis=1)
    has_missing = (gt < 0).any(axis=1)
    if include_missing:
        keep = has_alt | has_missing
    else:
        # drop partial calls such as 1/. as well as fully missing calls
        keep = has_alt & ~has_missing
    positions = ds["variant_position"].values
    expected = {
        int(pos): "/".join("." if a < 0 else str(int(a)) for a in call)
        for pos, call in zip(positions[keep], gt[keep])
    }

    output_path = str(tmp_path / "test_excludes_hom_ref.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
        site_mask=site_mask,
        include_missing=include_missing,
    )

    with gzip.open(output_path, "rt") as f:
        data_lines = [line for line in f if not line.startswith("#")]

    written = {}
    for line in data_lines:
        fields_row = line.strip().split("\t")
        written[int(fields_row[1])] = fields_row[9].split(":")[0]

    assert "0/0" not in written.values()
    assert written == expected


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_requires_sample_id(fixture, api: SnpVcfExporter, tmp_path):
    # sample_id is required: a VCF without an explicit sample basis for the calls it contains is not meaningful.
    region = api.contigs[0]
    output_path = str(tmp_path / "test_missing_args.vcf.gz")

    with pytest.raises(TypeError):
        api.snp_calls_to_vcf(output_path=output_path, region=region)  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        api.snp_calls_to_vcf(  # type: ignore[call-arg]
            output_path=output_path,
            region=region,
        )


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_sample_id_invalid(fixture, api: SnpVcfExporter, tmp_path):
    # A query in the right shape but for a sample_id that isn't part of
    # the the data release should be rejected, not silently
    # produce a zero-sample VCF. In practice snp_calls() itself already
    # raises for a query matching no samples.
    region = api.contigs[0]
    output_path = str(tmp_path / "test_zero_sample_query.vcf.gz")

    with pytest.raises(ValueError):
        api.snp_calls_to_vcf(
            output_path=output_path, region=region, sample_id="not_a_real_sample_id"
        )


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_overwrite(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)
    output_path = str(tmp_path / "test.vcf.gz")

    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
    )
    # Without overwrite, should error on existing file.
    with pytest.raises(ValueError, match="already exists"):
        api.snp_calls_to_vcf(
            output_path=output_path,
            region=region,
            sample_id=sample_id,
            overwrite=False,
        )

    # With overwrite, file should be rewritten.
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
        overwrite=True,
    )
    assert os.path.exists(output_path)
    with bgzf.BgzfReader(output_path, "rt") as f:
        assert f.readline().strip() == "##fileformat=VCFv4.3"


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_gzip(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)
    output_path = str(tmp_path / "test.vcf.gz")

    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
    )
    assert os.path.exists(output_path)

    # Verify it's valid gzip (BGZF is valid gzip, so this works either
    # way; the stronger, BGZF-specific check follows below).
    with gzip.open(output_path, "rt") as f:
        first_line = f.readline()
    assert first_line.strip() == "##fileformat=VCFv4.3"

    # Verify it's specifically valid BGZF, not just plain gzip: this is
    # what tools like tabix/bedtools require for .vcf.gz files. IGV also
    # relies on the "BC" extra subfield to decompress every block.
    with open(output_path, "rb") as f:
        data = f.read()
    assert data[12:14] == b"BC", "missing BGZF extra subfield"
    assert data.endswith(bgzf._bgzf_eof), "missing BGZF EOF marker"
    with bgzf.BgzfReader(output_path, "rt") as f:
        bgzf_text = "".join(iter(lambda: f.read(65536), ""))
    with gzip.open(output_path, "rt") as f:
        assert f.read() == bgzf_text

    if shutil.which("bgzip") is not None:
        result = subprocess.run(
            ["bgzip", "-t", output_path], capture_output=True, text=True
        )
        assert result.returncode == 0, f"not valid BGZF: {result.stderr}"


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_fields(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)

    # Test with additional FORMAT fields.
    output_path = str(tmp_path / "test_fields.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
        fields=("GT", "GQ"),
    )

    with gzip.open(output_path, "rt") as f:
        lines = f.readlines()

    # Check FORMAT header lines.
    format_lines = [line for line in lines if line.startswith("##FORMAT")]
    assert len(format_lines) == 2
    assert any("ID=GT" in line for line in format_lines)
    assert any("ID=GQ" in line for line in format_lines)

    # Check FORMAT column value.
    data_lines = [line for line in lines if not line.startswith("#")]
    assert len(data_lines) > 0
    first_data = data_lines[0].strip().split("\t")
    assert first_data[8] == "GT:GQ"

    # Each sample field should have two colon-separated values.
    for sample_val in first_data[9:]:
        parts = sample_val.split(":")
        assert len(parts) == 2, f"Expected GT:GQ, got {sample_val!r}"


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_fields_order(fixture, api: SnpVcfExporter, tmp_path):
    # The FORMAT column must come out in the same fixed order (GT, GQ,
    # AD, MQ) that the per-sample values are actually written in,
    # regardless of the order of `fields` as passed by the caller.
    # Previously the FORMAT column used the caller's order while values
    # were always written GT:GQ:AD:MQ, producing a VCF whose header lied
    # about which value was which — e.g. declaring the first value as
    # "MQ" when it was actually the GT string, which bcftools then
    # fails to parse.
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)

    output_path = str(tmp_path / "test_fields_order.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
        fields=("MQ", "AD", "GT", "GQ"),
    )

    with gzip.open(output_path, "rt") as f:
        lines = f.readlines()

    data_lines = [line for line in lines if not line.startswith("#")]
    assert len(data_lines) > 0

    for line in data_lines:
        fields_row = line.strip().split("\t")
        # FORMAT column must always be in this fixed order.
        assert fields_row[8] == "GT:GQ:AD:MQ"

        for sample_val in fields_row[9:]:
            gt, gq, ad, mq = sample_val.split(":")
            # GT is the only field allowed to contain "/"; if it ended
            # up anywhere else (or something else ended up in its
            # place), that's exactly the bug this test guards against.
            assert gt == "./." or "/" in gt
            assert "/" not in gq
            assert "/" not in ad
            assert "/" not in mq


@pytest.mark.skipif(shutil.which("bcftools") is None, reason="bcftools not installed")
@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_output_is_valid_per_bcftools(
    fixture, api: SnpVcfExporter, tmp_path
):
    # parse the output with bcftools, the way a real consumer would.
    # the MQ header Type=Integer/actual-float-value mismatch, and (via
    # the sanity-check warning below) declaring the reserved FORMAT/MQ
    # key as Type=Float instead of the spec-mandated Integer.
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)

    output_path = str(tmp_path / "test_bcftools_valid.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=region,
        sample_id=sample_id,
        fields=("MQ", "AD", "GT", "GQ"),
    )

    result = subprocess.run(
        ["bcftools", "view", "-v", "snps", output_path],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"bcftools failed to parse output: {result.stderr}"
    assert "Error" not in result.stderr
    # Not just error-free: bcftools' own header sanity check should not
    # flag any FORMAT field declarations against the VCF spec's
    # reserved-key type definitions (e.g. FORMAT/MQ is fixed as
    # Integer by the spec, regardless of the underlying data type).
    assert "should be declared as" not in result.stderr, result.stderr


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_fields_gt_required(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)
    output_path = str(tmp_path / "test_no_gt.vcf.gz")

    with pytest.raises(ValueError, match="GT must be included"):
        api.snp_calls_to_vcf(
            output_path=output_path,
            region=region,
            sample_id=sample_id,
            fields=("GQ",),
        )


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_fields_unknown(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)
    output_path = str(tmp_path / "test_unknown_field.vcf.gz")

    with pytest.raises(ValueError, match="Unknown FORMAT fields"):
        api.snp_calls_to_vcf(
            output_path=output_path,
            region=region,
            sample_id=sample_id,
            fields=("GT", "DP"),
        )


@pytest.mark.parametrize("filename", ["test.vcf", "test.vcf.bgz", "test.gz"])
@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_output_path_suffix(
    fixture, api: SnpVcfExporter, tmp_path, filename
):
    region = api.contigs[0]
    all_sample_sets = api.sample_sets()["sample_set"].to_list()
    sample_sets = [all_sample_sets[0]]
    sample_id, _ = _pick_single_sample_query(api, sample_sets)
    output_path = str(tmp_path / filename)

    with pytest.raises(ValueError, match="must end with .vcf.gz"):
        api.snp_calls_to_vcf(
            output_path=output_path,
            region=region,
            sample_id=sample_id,
        )
    assert not os.path.exists(output_path)


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_missing_optional_fields(
    fixture, api: SnpVcfExporter, tmp_path, monkeypatch
):
    # If GQ, AD or MQ are requested but the dataset has no such array,
    # the FORMAT column still lists them and their values are written
    # as missing (".").
    sample = str(api.sample_metadata()["sample_id"].iloc[0])
    contig = api.contigs[0]
    call_genotype = np.array([[[0, 1]], [[-1, -1]], [[2, 2]]], dtype="i1")
    ds = _synthetic_snp_calls(sample, contig, call_genotype, [100, 200, 300])
    monkeypatch.setattr(api, "snp_calls", lambda **kwargs: ds)

    output_path = str(tmp_path / "test_missing_optional.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=contig,
        sample_id=sample,
        fields=("GT", "GQ", "AD", "MQ"),
        include_missing=True,
    )

    with gzip.open(output_path, "rt") as f:
        lines = f.readlines()
    data_lines = [line for line in lines if not line.startswith("#")]

    written = {}
    for line in data_lines:
        fields_row = line.strip().split("\t")
        assert fields_row[8] == "GT:GQ:AD:MQ"
        written[int(fields_row[1])] = fields_row[9]
    assert written == {
        100: "0/1:.:.:.",
        200: "./.:.:.:.",
        300: "2/2:.:.:.",
    }


@pytest.mark.parametrize("include_missing", [False, True])
@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_synthetic_genotypes(
    fixture, api: SnpVcfExporter, tmp_path, monkeypatch, include_missing
):
    # Deterministic check on a small synthetic dataset:  hom-ref
    # sites are dropped, missing alleles are written "." if
    # include_missing=TRUE.
    sample = str(api.sample_metadata()["sample_id"].iloc[0])
    contig = api.contigs[0]

    call_genotype = np.array(
        [
            [[0, 1]],  # het
            [[0, 0]],  # hom-ref -> never written
            [[-1, -1]],  # missing -> written only if include_missing
            [[1, 3]],  # het for two alternate alleles
            [[2, 2]],  # hom-alt
            [[0, -1]],  # partial, ref only -> written only if include_missing
            [[1, -1]],  # partial, has alt -> always written
        ],
        dtype="i1",
    )
    positions = [100, 200, 300, 400, 500, 600, 700]
    expected = {
        100: "0/1",
        400: "1/3",
        500: "2/2",
    }
    if include_missing:
        expected.update({300: "./.", 600: "0/.", 700: "1/."})

    ds = _synthetic_snp_calls(sample, contig, call_genotype, positions)
    monkeypatch.setattr(api, "snp_calls", lambda **kwargs: ds)

    output_path = str(tmp_path / "test_synthetic.vcf.gz")
    api.snp_calls_to_vcf(
        output_path=output_path,
        region=contig,
        sample_id=sample,
        include_missing=include_missing,
    )

    with gzip.open(output_path, "rt") as f:
        lines = f.readlines()
    data_lines = [line for line in lines if not line.startswith("#")]

    written = {}
    for line in data_lines:
        fields_row = line.strip().split("\t")
        pos = int(fields_row[1])
        assert fields_row[3] == "A"
        assert fields_row[4] == "C,T,G"
        written[pos] = fields_row[9].split(":")[0]
    assert written == expected


@parametrize_with_cases("fixture,api", cases=".")
def test_vcf_exporter_site_mask(fixture, api: SnpVcfExporter, tmp_path):
    region = api.contigs[0]
    sample_set = api.sample_sets()["sample_set"].iloc[0]
    sample_id, _ = _pick_single_sample_query(api, [sample_set])

    def vcf_positions(site_mask):
        output_path = str(tmp_path / f"{site_mask}.vcf.gz")
        api.snp_calls_to_vcf(
            output_path=output_path,
            region=region,
            sample_id=sample_id,
            site_mask=site_mask,
        )
        with gzip.open(output_path, "rt") as f:
            return {int(line.split("\t")[1]) for line in f if not line.startswith("#")}

    unmasked = vcf_positions(None)

    # Expected site filters are read directly from the site filters data,
    # independently of snp_calls().
    all_pos = api.snp_sites(region=region, field="POS").compute()

    # Check every mask, rather than a random one, so masking is always exercised.
    masked_by_mask = {}
    for site_mask in api.site_mask_ids:
        masked = masked_by_mask[site_mask] = vcf_positions(site_mask)
        filter_pass = api.site_filters(region=region, mask=site_mask).compute()
        passing_pos = set(all_pos[filter_pass].tolist())

        # Every site written passes the mask.
        assert masked <= passing_pos
        # Masking only removes failing sites: nothing is added, and no
        # passing site is lost.
        assert masked == unmasked & passing_pos

    # The simulated data should make the mask remove at least one site,
    # otherwise the checks above are not exercising anything.
    assert any(masked != unmasked for masked in masked_by_mask.values())

    # An unknown mask is rejected.
    with pytest.raises(ValueError, match="Invalid site mask"):
        api.snp_calls_to_vcf(
            output_path=str(tmp_path / "bad.vcf.gz"),
            region=region,
            sample_id=sample_id,
            site_mask="not_a_mask",
        )
