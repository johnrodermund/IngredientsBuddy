"""NOVA group estimate from ingredient names, using marker lists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_MARKERS = Path(__file__).with_name("nova_markers.yaml")


@dataclass(frozen=True)
class NovaMarkers:
    group4: tuple[str, ...]
    group2: tuple[str, ...]


def load_nova_markers(path: Path = DEFAULT_MARKERS) -> NovaMarkers:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return NovaMarkers(
        group4=tuple(m.lower() for m in data["group4"]),
        group2=tuple(m.lower() for m in data["group2"]),
    )


def estimate_nova(names: list[str], markers: NovaMarkers) -> int:
    lowered = [n.lower() for n in names]
    if any(m in n for n in lowered for m in markers.group4):
        return 4
    culinary = [any(m in n for m in markers.group2) for n in lowered]
    if any(culinary) and not all(culinary):
        return 3
    if lowered and all(culinary):
        return 2
    return 1
