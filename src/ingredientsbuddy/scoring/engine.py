"""Scoring: raw = weighted mean of (step points x role multiplier), mapped to 1-4.

Everything comes from the versioned rules file; nothing is decided here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    sub_list_power: float = 1.0  # inside a sub-list ("position"): 1 / (place + offset) ** power
    # OFF nutrient key -> {ingredient name: grams of that nutrient per gram of ingredient}
    nutrient_caps: dict[str, dict[str, float]] = field(default_factory=dict)
    # OFF nutrient key -> grams per serving below which a US label prints 0 (scan.panel_limits)
    nutrient_label_floors: dict[str, float] = field(default_factory=dict)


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


SUB_LIST_SPLITS = ("equal", "position")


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
        sub_list_power=float(position.get("sub_list_power", 1.0)),
        role_by_function=role_by_function,
        nutrient_caps={
            str(nutrient): {str(name).lower(): float(content) for name, content in names.items()}
            for nutrient, names in (data.get("nutrient_caps") or {}).items()
        },
        nutrient_label_floors={
            str(k): float(v) for k, v in (data.get("nutrient_label_floors") or {}).items()
        },
    )


@dataclass(frozen=True)
class CapItem:
    names: tuple[str, ...]  # canonical name first, then the label's name
    weight: float
    minor: bool
    known: bool = True  # has a step; only known items receive weight taken off others


def cap_weights(items: list[CapItem], nutrients_100g: dict[str, float], rules: Rules) -> list[float]:
    """Weights after the nutrition panel caps (rules.nutrient_caps). `items` are in label order.

    Each weight's share of the total is read as a percent of the product. For each capped
    nutrient, the ingredients that supply it may imply at most the panel's grams per 100 g;
    if they imply more, they are scaled down together. US labels list ingredients by weight,
    so an item listed after a capped one may not outweigh it and is trimmed to its weight, but
    never below its own original weight x rules.minor_factor (a tiny panel value must not wipe
    out every later ingredient). Everything taken off goes to the uncapped, non-minor items
    listed before the first capped one that have a step, in proportion (so a cap never lowers
    the score's coverage). Total weight is unchanged. Nothing changes for a nutrient missing
    from the panel or at 0 (a label rounding artefact, see scan.panel_limits), or when no known
    item before the capped ones can take the weight.
    """
    weights = [i.weight for i in items]
    total = sum(weights)
    if total <= 0:
        return weights

    def content(item: CapItem, table: dict[str, float]) -> float | None:
        for name in item.names:
            if name.lower() in table:
                return table[name.lower()]
        return None

    in_any = {
        k for k, item in enumerate(items)
        if any(content(item, t) is not None for t in rules.nutrient_caps.values())
    }
    for nutrient, table in rules.nutrient_caps.items():
        limit = nutrients_100g.get(nutrient)
        if limit is None or limit <= 0:
            continue
        supplied = [(k, c) for k, item in enumerate(items) if (c := content(item, table)) is not None]
        implied = sum(weights[k] / total * 100 * c for k, c in supplied)
        if not supplied or implied <= limit:
            continue
        first = supplied[0][0]
        receivers = [
            k for k in range(first) if k not in in_any and not items[k].minor and items[k].known
        ]
        if not receivers:
            continue
        factor = limit / implied
        excess = 0.0
        for k, _ in supplied:
            excess += weights[k] * (1 - factor)
            weights[k] *= factor
        capped = {k for k, _ in supplied}
        ceiling = None
        for k in range(first, len(items)):
            if k in capped:
                ceiling = weights[k] if ceiling is None else min(ceiling, weights[k])
            elif ceiling is not None:
                floor = max(ceiling, items[k].weight * rules.minor_factor)
                if weights[k] > floor:
                    excess += weights[k] - floor
                    weights[k] = floor
        base = sum(weights[k] for k in receivers)
        for k in receivers:
            weights[k] += excess * weights[k] / base
    return weights


def role_for_function(function: str, rules: Rules) -> str:
    """The default role of an ingredient whose main job is `function` (rules.yaml role_by_function)."""
    return rules.role_by_function[function]


def leaf_weights(
    items: list[ParsedIngredient], rules: Rules
) -> list[tuple[ParsedIngredient, float]]:
    """Weight of every leaf: 1 / (position + offset), times minor_factor for minor items.

    A sub-list shares its parent's weight. With rules.sub_list_split == "position" its items
    are weighed by order (1 / (place in the sub-list + offset) ** sub_list_power, minor ones
    times minor_factor) and scaled to sum to the parent's weight; with "equal" they share it equally.
    """

    def raw(index: int, item: ParsedIngredient, power: float = 1.0) -> float:
        weight = 1.0 / (index + rules.position_offset) ** power
        return weight * rules.minor_factor if item.minor else weight

    def spread(item: ParsedIngredient, weight: float) -> list[tuple[ParsedIngredient, float]]:
        if not item.sub:
            return [(item, weight)]
        if rules.sub_list_split == "position":
            parts = [raw(i, s, rules.sub_list_power) for i, s in enumerate(item.sub)]
        else:
            parts = [1.0] * len(item.sub)
        total = sum(parts)
        return [pair for s, part in zip(item.sub, parts) for pair in spread(s, weight * part / total)]

    result: list[tuple[ParsedIngredient, float]] = []
    for item in items:
        result.extend(spread(item, raw(item.position, item)))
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
