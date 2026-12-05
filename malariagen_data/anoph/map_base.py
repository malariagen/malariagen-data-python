"""Shared set-up for the interactive maps drawn with ipyleaflet."""

from typing import Optional

import ipyleaflet  # type: ignore

from . import map_params
from .base import AnophelesBase


class AnophelesMapBase(AnophelesBase):
    """Builds and configures ipyleaflet maps, so analysis classes only add their own layers."""

    @staticmethod
    def _resolve_basemap(basemap: Optional[map_params.basemap]):
        """Turn a basemap abbreviation, provider or layer into something `ipyleaflet.Map` accepts."""
        if isinstance(basemap, str):
            # Support case-insensitive basemap abbreviations.
            basemap_abbrevs = map_params.basemap_abbrevs
            basemap_str = basemap.lower()
            if basemap_str not in basemap_abbrevs:
                raise ValueError(
                    f"Basemap abbreviation not recognised: {basemap_str!r}; try one of {list(basemap_abbrevs.keys())}"
                )
            return basemap_abbrevs[basemap_str]
        if basemap is None:
            return ipyleaflet.basemaps.Esri.WorldImagery
        # Expect dict or TileProvider or TileLayer.
        return basemap

    @staticmethod
    def _create_map(
        center: map_params.center,
        zoom: map_params.zoom,
        basemap=None,
        height: Optional[map_params.height] = None,
        width: Optional[map_params.width] = None,
        scale_control: bool = False,
    ) -> ipyleaflet.Map:
        """Create an `ipyleaflet.Map`. `basemap` is passed through as is (see `_resolve_basemap`);
        when it is None, ipyleaflet's default basemap is used. `height` and `width` accept pixels
        as an int or any CSS size as a string."""
        kwargs = {"center": center, "zoom": zoom}
        if basemap is not None:
            kwargs["basemap"] = basemap
        m = ipyleaflet.Map(**kwargs)
        if scale_control:
            m.add(ipyleaflet.ScaleControl(position="bottomleft"))
        if height is not None:
            m.layout.height = f"{height}px" if isinstance(height, int) else height
        if width is not None:
            m.layout.width = f"{width}px" if isinstance(width, int) else width
        return m
