"""Scoring: raw = weighted mean of (step points x role multiplier), mapped to 1-4.

Everything comes from the versioned rules file; nothing is decided here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

DEFAULT_RULES = Path(__file__).with_name("rules.yaml")


@dataclass(frozen=True)
class Rules:
    version: str
    step_points: dict[int, float]
    role_multiplier: dict[str, float]
    single_ingredient_ignores_role: bool
    thresholds: tuple[float, ...]
    min_known_weight_share: float
    role_overrides: dict[str, dict[str, str]]


@dataclass(frozen=True)
class ScoringItem:
    name: str
    step: int | None
    role: Literal["functional", "cosmetic"] | None
    weight: float


@dataclass(frozen=True)
class ScoreResult:
    score: int | None
    raw: float | None
    provisional: bool
    rules_version: str
    contributions: list[tuple[str, float]]


def load_rules(path: Path = DEFAULT_RULES) -> Rules:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Rules(
        version=str(data["version"]),
        step_points={int(k): float(v) for k, v in data["step_points"].items()},
        role_multiplier={k: float(v) for k, v in data["role_multiplier"].items()},
        single_ingredient_ignores_role=bool(data["single_ingredient_ignores_role"]),
        thresholds=tuple(float(t) for t in data["thresholds"]),
        min_known_weight_share=float(data["min_known_weight_share"]),
        role_overrides={
            tag: {name.lower(): role for name, role in overrides.items()}
            for tag, overrides in (data.get("role_overrides") or {}).items()
        },
    )


def role_for(
    name: str, default_role: str | None, category_tags: list[str], rules: Rules
) -> str | None:
    """Category tags run general -> specific, so look at the most specific first."""
    key = name.strip().lower()
    for tag in reversed(category_tags):
        override = rules.role_overrides.get(tag, {}).get(key)
        if override is not None:
            return override
    return default_role


def score_product(items: list[ScoringItem], rules: Rules) -> ScoreResult:
    if not items:
        return ScoreResult(None, None, False, rules.version, [])
    known = [i for i in items if i.step is not None]
    provisional = len(known) < len(items)
    total_weight = sum(i.weight for i in items)
    known_weight = sum(i.weight for i in known)
    ignore_role = rules.single_ingredient_ignores_role and len(items) == 1

    contributions: list[tuple[str, float]] = []
    for item in known:
        mult = 1.0 if ignore_role or item.role is None else rules.role_multiplier[item.role]
        contributions.append((item.name, item.weight * rules.step_points[item.step] * mult))

    if not known or known_weight < rules.min_known_weight_share * total_weight:
        return ScoreResult(None, None, provisional, rules.version, contributions)

    raw = sum(points for _, points in contributions) / known_weight
    score = 1 + sum(raw >= t for t in rules.thresholds)
    return ScoreResult(score, raw, provisional, rules.version, contributions)
