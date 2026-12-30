import ipyleaflet  # type: ignore
import pytest

from malariagen_data.anoph import map_params
from malariagen_data.anoph.map_base import AnophelesMapBase


def test_resolve_basemap_abbreviation_is_case_insensitive():
    expected = map_params.basemap_abbrevs["opentopomap"]
    assert AnophelesMapBase._resolve_basemap("OpenTopoMap") == expected


def test_resolve_basemap_unknown_abbreviation():
    with pytest.raises(ValueError, match="not recognised"):
        AnophelesMapBase._resolve_basemap("foobar")


def test_resolve_basemap_default_and_passthrough():
    assert (
        AnophelesMapBase._resolve_basemap(None) == ipyleaflet.basemaps.Esri.WorldImagery
    )
    provider = ipyleaflet.basemaps.OpenTopoMap
    assert AnophelesMapBase._resolve_basemap(provider) is provider


def test_create_map_defaults():
    m = AnophelesMapBase._create_map(center=(-2, 20), zoom=3)
    assert isinstance(m, ipyleaflet.Map)
    assert tuple(m.center) == (-2, 20)
    assert m.zoom == 3
    assert not any(isinstance(c, ipyleaflet.ScaleControl) for c in m.controls)


@pytest.mark.parametrize(
    "height,width,expected_height,expected_width",
    [(300, 500, "300px", "500px"), ("50vh", "100%", "50vh", "100%")],
)
def test_create_map_size_and_scale_control(
    height, width, expected_height, expected_width
):
    m = AnophelesMapBase._create_map(
        center=(0, 0),
        zoom=2,
        basemap=ipyleaflet.basemaps.OpenTopoMap,
        height=height,
        width=width,
        scale_control=True,
    )
    assert m.layout.height == expected_height
    assert m.layout.width == expected_width
    assert any(isinstance(c, ipyleaflet.ScaleControl) for c in m.controls)
