"""Mapdraw: where a place's marker sits on the still SVG maps.

Pure arithmetic: no network, no database. The base maps (`web/static/map-world.svg`,
`map-us.svg`) are drawn by `scripts/build_basemaps.py` with `project_unclipped` below, so the
markers and the land outlines cannot disagree.

- world: equirectangular, view box 0 0 720 360, x = (lon + 180) * 2, y = (90 - lat) * 2.
- us: Albers equal-area conic (standard parallels 29.5 N and 45.5 N, origin 37.5 N 96 W),
  scaled so the lower 48 fill the view box 0 0 720 450. Alaska and Hawaii fall outside it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ingredientsbuddy.places import Place

View = Literal["world", "us"]

SIZE: dict[View, tuple[int, int]] = {"world": (720, 360), "us": (720, 450)}
HREF: dict[View, str] = {"world": "/static/map-world.svg", "us": "/static/map-us.svg"}

# Markers are drawn r=12 (the "most likely" ring r=15), so two must sit about 26 units apart to
# stay readable.
TOO_CLOSE = 26.0  # a marker nearer than this to an earlier one on the same view is moved...
NUDGE = 28.0  # ...to the first free spot on a ring of 8 directions this far away, then twice as far
# The spots a marker may take, in order: its true spot, then east first round each ring. A marker is
# never moved further than 2 * NUDGE; with no free spot it is drawn on its true spot.
_OFFSETS = [(0.0, 0.0)] + [
    (ring * NUDGE * math.cos(math.radians(a)), ring * NUDGE * math.sin(math.radians(a)))
    for ring in (1, 2)
    for a in range(0, 360, 45)
]

# Albers equal-area conic on a unit sphere (Snyder, "Map Projections: A Working Manual", p. 100).
_PHI1, _PHI2 = math.radians(29.5), math.radians(45.5)
_PHI0, _LON0 = math.radians(37.5), -96.0
_N = (math.sin(_PHI1) + math.sin(_PHI2)) / 2
_C = math.cos(_PHI1) ** 2 + 2 * _N * math.sin(_PHI1)
_RHO0 = math.sqrt(_C - 2 * _N * math.sin(_PHI0)) / _N
# Unit-sphere coordinates to the view box: the lower 48 span about x -0.457..0.456 and
# y -0.229..0.258, so this scale leaves a margin of roughly 13 units left and right, 40 top and bottom.
_US_SCALE = 760.0
_US_X0, _US_Y0 = 360.0, 236.0  # where the origin (37.5 N 96 W) lands


def project_unclipped(view: View, lat: float, lon: float) -> tuple[float, float]:
    """Where (lat, lon) lands on `view`'s coordinates, even when that is off the view box."""
    if view == "world":
        return float((lon + 180) * 2), float((90 - lat) * 2)
    delta = (lon - _LON0 + 180) % 360 - 180  # degrees east of the central meridian, -180..180
    theta = _N * math.radians(delta)
    rho = math.sqrt(_C - 2 * _N * math.sin(math.radians(lat))) / _N
    x, y = rho * math.sin(theta), _RHO0 - rho * math.cos(theta)
    return _US_X0 + _US_SCALE * x, _US_Y0 - _US_SCALE * y


def inside(view: View, x: float, y: float) -> bool:
    width, height = SIZE[view]
    return 0 <= x <= width and 0 <= y <= height


def project(view: View, lat: float, lon: float) -> tuple[float, float] | None:
    """Where (lat, lon) lands on `view`, or None when it falls outside the view box."""
    x, y = project_unclipped(view, lat, lon)
    return (x, y) if inside(view, x, y) else None


@dataclass(frozen=True)
class Marker:
    number: int
    x: float  # where the marker is drawn
    y: float
    rating: str
    anchor_x: float  # the place's true spot; differs from (x, y) when the marker was moved aside
    anchor_y: float

    @property
    def moved(self) -> bool:
        return (self.x, self.y) != (self.anchor_x, self.anchor_y)


@dataclass(frozen=True)
class MapView:
    view: View
    width: int
    height: int
    href: str
    markers: tuple[Marker, ...]


def _is_us(place: Place) -> bool:
    return place.kind == "state" or place.key.startswith("region:us-")


def _map_view(view: View, points: Sequence[tuple[int, Place, str]]) -> MapView:
    markers: list[Marker] = []
    for number, place, rating in points:
        spot = project(view, place.lat, place.lon)
        if spot is None:
            continue
        ax, ay = spot
        x, y = next(
            (
                (ax + dx, ay + dy) for dx, dy in _OFFSETS
                if inside(view, ax + dx, ay + dy)
                and not any(math.hypot(ax + dx - m.x, ay + dy - m.y) < TOO_CLOSE for m in markers)
            ),
            spot,
        )
        markers.append(Marker(number, x, y, rating, ax, ay))
    width, height = SIZE[view]
    return MapView(view, width, height, HREF[view], tuple(markers))


def views(points: Sequence[tuple[int, Place, str]]) -> tuple[MapView, ...]:
    """The maps for (number, place, rating) points: a world map when there is any point, and a US
    map as well when two or more US states or US regions land on it (they appear on both).

    Only US points that land on the US view count: Alaska and Hawaii fall outside it, so they are
    on the world map only, and Alaska plus one lower-48 state gives no US map."""
    if not points:
        return ()
    world = _map_view("world", points)
    us = _map_view("us", [p for p in points if _is_us(p[1])])
    return (world, us) if len(us.markers) >= 2 else (world,)
