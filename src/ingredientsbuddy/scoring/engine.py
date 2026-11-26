"""Scoring: raw = weighted mean of (step points x role multiplier), mapped to 1-4.

Everything comes from the versioned rules file; nothing is decided here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from ingredientsbuddy.parsing import ParsedIngredient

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
    position_offset: float
    minor_factor: float
    sub_list_split: str
    role_by_function: dict[str, str]  # primary_function -> default role of a researched ingredient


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


SUB_LIST_SPLITS = ("equal",)


def load_rules(path: Path = DEFAULT_RULES) -> Rules:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    position = data["position_weight"]
    if position["sub_list"] not in SUB_LIST_SPLITS:
        raise ValueError(f"position_weight.sub_list must be one of {SUB_LIST_SPLITS}")
    role_multiplier = {k: float(v) for k, v in data["role_multiplier"].items()}
    role_by_function = {str(k): str(v) for k, v in data["role_by_function"].items()}
    if bad := {f: r for f, r in role_by_function.items() if r not in role_multiplier}:
        raise ValueError(f"role_by_function: unknown role for {sorted(bad)}")
    return Rules(
        version=str(data["version"]),
        step_points={int(k): float(v) for k, v in data["step_points"].items()},
        role_multiplier=role_multiplier,
        single_ingredient_ignores_role=bool(data["single_ingredient_ignores_role"]),
        thresholds=tuple(float(t) for t in data["thresholds"]),
        min_known_weight_share=float(data["min_known_weight_share"]),
        role_overrides={
            tag: {name.lower(): role for name, role in overrides.items()}
            for tag, overrides in (data.get("role_overrides") or {}).items()
        },
        position_offset=float(position["offset"]),
        minor_factor=float(position["minor_factor"]),
        sub_list_split=str(position["sub_list"]),
        role_by_function=role_by_function,
    )


def role_for_function(function: str, rules: Rules) -> str:
    """The default role of an ingredient whose main job is `function` (rules.yaml role_by_function)."""
    return rules.role_by_function[function]


def leaf_weights(
    items: list[ParsedIngredient], rules: Rules
) -> list[tuple[ParsedIngredient, float]]:
    """Weight of every leaf: 1 / (position + offset), times minor_factor for minor items;
    a sub-list shares its parent's weight equally (rules.sub_list_split == "equal")."""

    def spread(item: ParsedIngredient, weight: float) -> list[tuple[ParsedIngredient, float]]:
        if not item.sub:
            return [(item, weight)]
        share = weight / len(item.sub)
        return [pair for s in item.sub for pair in spread(s, share)]

    result: list[tuple[ParsedIngredient, float]] = []
    for item in items:
        weight = 1.0 / (item.position + rules.position_offset)
        if item.minor:
            weight *= rules.minor_factor
        result.extend(spread(item, weight))
    return result


def effective_role(
    names: list[str], default_role: str | None, category_tags: list[str], rules: Rules
) -> tuple[str | None, str | None]:
    """(role, category tag of the override that applied, or None).

    `names` are tried in order (canonical name first, then the label's name). Category tags
    run general -> specific, so the most specific is looked at first.
    """
    keys = [n.strip().lower() for n in names]
    for tag in reversed(category_tags):
        overrides = rules.role_overrides.get(tag, {})
        for key in keys:
            if key in overrides:
                return overrides[key], tag
    return default_role, None


def role_for(
    name: str, default_role: str | None, category_tags: list[str], rules: Rules
) -> str | None:
    return effective_role([name], default_role, category_tags, rules)[0]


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
