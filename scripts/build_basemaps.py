"""Builds the two still base maps, `map-world.svg` and `map-us.svg`, from Natural Earth.

Usage:
    uv run python scripts/build_basemaps.py COUNTRIES.geojson STATES.geojson OUT_DIR

COUNTRIES is Natural Earth 1:110m `admin_0_countries`, STATES 1:110m `admin_1_states_provinces`
(both public domain, GeoJSON). OUT_DIR is normally `src/ingredientsbuddy/web/static`.

Land outlines only: one path, one fill, one stroke, no text, no script, no external reference.
The projection comes from `ingredientsbuddy.mapdraw`, so the markers drawn on top line up.
Coordinates are rounded to one decimal; repeated points after rounding are dropped, and so is a
ring that lands wholly outside the view box (on the US map only the lower 48 and DC are kept).
Exits non-zero, writing nothing, when no state is in the lower 48 or a map would be empty.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from ingredientsbuddy.mapdraw import SIZE, View, inside, project_unclipped

FILES: dict[View, str] = {"world": "map-world.svg", "us": "map-us.svg"}
NOT_LOWER_48 = frozenset({"AK", "HI"})

# The SVG namespace is required for a standalone .svg file to render when embedded by reference.
SVG_NS = "http://www.w3.org/2000/svg"
FILL = "#e9e5dc"
STROKE = "#a39c8c"


def _num(value: float) -> str:
    """One decimal, without a trailing ".0"."""
    return f"{round(value, 1):g}"


def rings(geometry: dict) -> Iterator[list[list[float]]]:
    """Every ring (outer and holes) of a Polygon or MultiPolygon, as [lon, lat] lists."""
    if geometry["type"] == "Polygon":
        yield from geometry["coordinates"]
    elif geometry["type"] == "MultiPolygon":
        for polygon in geometry["coordinates"]:
            yield from polygon
    else:
        raise ValueError(f"unsupported geometry type {geometry['type']!r}")


def ring_path(view: View, ring: Sequence[Sequence[float]]) -> str | None:
    """A ring as path data ("Mx y x y ...Z"), or None when it lies wholly outside the view box
    or rounds to fewer than three distinct points."""
    projected = [project_unclipped(view, lat, lon) for lon, lat, *_ in ring]
    if not any(inside(view, x, y) for x, y in projected):
        return None
    points: list[tuple[str, str]] = []
    for x, y in projected:
        point = (_num(x), _num(y))
        if not points or points[-1] != point:
            points.append(point)
    if len(points) > 1 and points[-1] == points[0]:
        points.pop()  # "Z" closes the ring
    if len(points) < 3:
        return None
    return "M" + " ".join(f"{x} {y}" for x, y in points) + "Z"


def svg(view: View, features: Sequence[dict]) -> str:
    """Raises ValueError when no ring lands on the view (the map would be empty)."""
    width, height = SIZE[view]
    paths = (ring_path(view, ring) for feature in features for ring in rings(feature["geometry"]))
    d = "".join(p for p in paths if p is not None)
    if not d:
        raise ValueError(f"{FILES[view]} would be empty: no outline lands on the {view} view")
    return (
        f'<svg xmlns="{SVG_NS}" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
        f'<path fill="{FILL}" stroke="{STROKE}" stroke-width="0.5" stroke-linejoin="round" '
        f'fill-rule="evenodd" d="{d}"/></svg>\n'
    )


def _prop(feature: dict, name: str) -> str | None:
    properties = feature.get("properties") or {}
    return properties.get(name, properties.get(name.upper()))


def is_lower_48(feature: dict) -> bool:
    """A US state other than Alaska and Hawaii, or DC."""
    return _prop(feature, "adm0_a3") == "USA" and _prop(feature, "postal") not in NOT_LOWER_48


def world_svg(countries: dict) -> str:
    return svg("world", countries["features"])


def us_svg(states: dict) -> str:
    """Raises ValueError when no feature is a lower-48 state or DC (wrong file or property names)."""
    lower_48 = [f for f in states["features"] if is_lower_48(f)]
    if not lower_48:
        raise ValueError("no feature in the states file is in the lower 48 (expected adm0_a3 'USA' and a postal code)")
    return svg("us", lower_48)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build map-world.svg and map-us.svg from Natural Earth.")
    parser.add_argument("countries", type=Path, help="Natural Earth 1:110m admin_0_countries GeoJSON")
    parser.add_argument("states", type=Path, help="Natural Earth 1:110m admin_1_states_provinces GeoJSON")
    parser.add_argument("out_dir", type=Path, help="where to write the two SVG files")
    args = parser.parse_args(argv)
    try:  # both maps are built before either is written, so a failure leaves nothing half-done
        outputs = {
            "world": world_svg(json.loads(args.countries.read_text("utf-8"))),
            "us": us_svg(json.loads(args.states.read_text("utf-8"))),
        }
    except ValueError as error:
        raise SystemExit(f"build_basemaps: {error}") from error
    for view, text in outputs.items():
        path = args.out_dir / FILES[view]
        path.write_text(text, "utf-8", newline="\n")
        print(f"{path}: {len(text.encode('utf-8'))} bytes")


if __name__ == "__main__":
    main()
