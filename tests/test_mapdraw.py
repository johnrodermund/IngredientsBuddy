import importlib.util
import json
from pathlib import Path

import pytest

from ingredientsbuddy import mapdraw, places

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "src" / "ingredientsbuddy" / "web" / "static"
BASEMAPS = (STATIC / "map-world.svg", STATIC / "map-us.svg")


def _load_script():
    spec = importlib.util.spec_from_file_location("build_basemaps", ROOT / "scripts" / "build_basemaps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_basemaps = _load_script()


def _place(key: str) -> places.Place:
    place = places.get(key)
    assert place is not None, key
    return place


# --- projections -----------------------------------------------------------------------------


def test_world_projection():
    assert mapdraw.project("world", 0, 0) == (360.0, 180.0)
    assert mapdraw.project("world", 90, -180) == (0.0, 0.0)


def test_us_projection_inside():
    mn = mapdraw.project("us", 46.3, -94.3)
    tx = mapdraw.project("us", 31.5, -99.3)
    ny = mapdraw.project("us", 42.9, -75.5)
    assert mn is not None and tx is not None and ny is not None
    assert 0 < mn[0] < 720 and 0 < mn[1] < 450
    assert mn[1] < tx[1]
    assert mn[0] < ny[0]


def test_us_projection_outside():
    assert mapdraw.project("us", 21.3, -157.8) is None  # Hawaii
    assert mapdraw.project("us", 48.8, 2.3) is None  # Paris


def test_us_projection_fits_lower_48():
    # The corners of the lower 48 (Cape Flattery, Maine, Key West, San Diego) all land on the view.
    for lat, lon in [(48.4, -124.7), (47.5, -67.0), (24.5, -81.8), (32.7, -117.2)]:
        assert mapdraw.project("us", lat, lon) is not None, (lat, lon)
    assert mapdraw.project("us", 61.2, -149.9) is None  # Anchorage


# --- views and markers -----------------------------------------------------------------------


def test_world_only():
    result = mapdraw.views([(4, _place("it"), "Most likely")])
    assert len(result) == 1
    (world,) = result
    assert world.view == "world"
    assert (world.width, world.height, world.href) == (720, 360, "/static/map-world.svg")
    assert len(world.markers) == 1
    assert world.markers[0].number == 4
    assert world.markers[0].rating == "Most likely"


def test_us_view_added():
    points = [(1, _place("us-mn"), "Most likely"), (2, _place("us-ia"), "Generic"), (3, _place("br"), "Generic")]
    result = mapdraw.views(points)
    assert tuple(v.view for v in result) == ("world", "us")
    world, us = result
    assert len(world.markers) == 3
    assert len(us.markers) == 2
    assert (us.width, us.height, us.href) == (720, 450, "/static/map-us.svg")
    assert [m.number for m in us.markers] == [1, 2]


def test_us_view_counts_us_regions():
    region = next(p for p in places.ALL_PLACES if p.key.startswith("region:us-"))
    result = mapdraw.views([(1, region, "Generic"), (2, _place("us-ca"), "Generic")])
    assert tuple(v.view for v in result) == ("world", "us")


def test_one_us_state_is_world_only():
    result = mapdraw.views([(1, _place("us-mn"), "Most likely"), (2, _place("br"), "Generic")])
    assert tuple(v.view for v in result) == ("world",)


def test_overlap_offset():
    it = _place("it")
    (world,) = mapdraw.views([(1, it, "Most likely"), (2, it, "Generic")])
    first, second = world.markers
    assert second.x - first.x == pytest.approx(12)
    assert second.y == first.y


def test_overlap_offset_stacks():
    it = _place("it")
    (world,) = mapdraw.views([(1, it, "Generic"), (2, it, "Generic"), (3, it, "Generic")])
    xs = [m.x - world.markers[0].x for m in world.markers]
    assert xs == pytest.approx([0, 12, 24])


def test_no_points():
    assert mapdraw.views([]) == ()


def test_markers_and_views_are_frozen():
    (world,) = mapdraw.views([(1, _place("it"), "Generic")])
    with pytest.raises(AttributeError):
        world.markers[0].x = 1.0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        world.view = "us"  # type: ignore[misc]


# --- base-map build script -------------------------------------------------------------------


def _feature(geometry: dict, **properties) -> dict:
    return {"type": "Feature", "properties": properties, "geometry": geometry}


SQUARE = [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]]
HOLE = [[-5.0, -5.0], [-5.0, 5.0], [5.0, 5.0], [5.0, -5.0], [-5.0, -5.0]]
KANSAS = [[-102.05, 37.0], [-94.6, 37.0], [-94.6, 40.0], [-102.05, 40.0], [-102.05, 37.0]]
HAWAII = [[-156.0, 19.0], [-155.0, 19.0], [-155.0, 20.0], [-156.0, 20.0], [-156.0, 19.0]]

WORLD_FIXTURE = {
    "type": "FeatureCollection",
    "features": [
        _feature({"type": "Polygon", "coordinates": [SQUARE, HOLE]}, NAME="Squareland"),
        _feature(
            {"type": "MultiPolygon", "coordinates": [[KANSAS], [[[100.123, 1.0], [101.0, 1.0], [101.0, 2.0], [100.123, 1.0]]]]},
            NAME="Twoparts",
        ),
    ],
}

STATES_FIXTURE = {
    "type": "FeatureCollection",
    "features": [
        _feature({"type": "Polygon", "coordinates": [KANSAS]}, name="Kansas", postal="KS", adm0_a3="USA"),
        _feature({"type": "Polygon", "coordinates": [HAWAII]}, name="Hawaii", postal="HI", adm0_a3="USA"),
        _feature({"type": "Polygon", "coordinates": [KANSAS]}, name="Kansas look-alike", postal="ON", adm0_a3="CAN"),
    ],
}


def _path_d(svg: str) -> str:
    return svg.split(' d="', 1)[1].split('"', 1)[0]


def _plain(svg: str) -> None:
    assert svg.startswith("<svg")
    for banned in ("<script", "<image", "<text", "href"):
        assert banned not in svg
    assert svg.count("<path") == 1
    assert svg.count("fill=") == 1 and svg.count("stroke=") == 1


def test_world_svg_from_fixture():
    svg = build_basemaps.world_svg(WORLD_FIXTURE)
    _plain(svg)
    assert 'viewBox="0 0 720 360"' in svg
    d = _path_d(svg)
    assert d.count("M") == 4  # square, its hole, and both parts of the multipolygon
    assert d.count("Z") == 4
    assert "M340 200 380 200 380 160 340 160Z" in d  # the square, closing point dropped
    assert "M560.2 178" in d  # 100.123 E projects to 560.246 and is rounded to one decimal


def test_us_svg_keeps_lower_48_only():
    svg = build_basemaps.us_svg(STATES_FIXTURE)
    _plain(svg)
    assert 'viewBox="0 0 720 450"' in svg
    d = _path_d(svg)
    assert d.count("M") == 1  # Kansas only: Hawaii and the Canadian feature are dropped
    x, y = mapdraw.project("us", 37.0, -102.05)
    assert d.startswith(f"M{round(x, 1):g} {round(y, 1):g} ")


def test_ring_fully_outside_view_is_dropped():
    assert build_basemaps.ring_path("us", HAWAII) is None
    assert build_basemaps.ring_path("us", KANSAS) is not None


def test_ring_partly_outside_view_is_kept():
    # A ring reaching off the map keeps its outside vertices (the view box clips them).
    ring = [[-125.0, 45.0], [-140.0, 45.0], [-140.0, 47.0], [-125.0, 45.0]]
    d = build_basemaps.ring_path("us", ring)
    assert d is not None and d.count(" ") == 5


def test_ring_rounded_to_a_point_is_dropped():
    tiny = [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.0]]
    assert build_basemaps.ring_path("world", tiny) is None


def test_script_writes_both_files(tmp_path):
    countries = tmp_path / "countries.geojson"
    states = tmp_path / "states.geojson"
    countries.write_text(json.dumps(WORLD_FIXTURE), "utf-8")
    states.write_text(json.dumps(STATES_FIXTURE), "utf-8")
    out = tmp_path / "out"
    out.mkdir()
    build_basemaps.main([str(countries), str(states), str(out)])
    assert (out / "map-world.svg").read_text("utf-8") == build_basemaps.world_svg(WORLD_FIXTURE)
    assert (out / "map-us.svg").read_text("utf-8") == build_basemaps.us_svg(STATES_FIXTURE)


@pytest.mark.skipif(
    not all(p.exists() for p in BASEMAPS),
    reason="base maps not built yet: needs owner OK for the Natural Earth download",
)
def test_basemaps_are_plain():
    for path in BASEMAPS:
        text = path.read_text("utf-8")
        assert text.startswith("<svg")
        for banned in ("http", "<script", "<image", "<text"):
            assert banned not in text, (path.name, banned)
        assert path.stat().st_size < 150_000
