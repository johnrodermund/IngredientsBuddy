from dataclasses import dataclass, replace
from typing import Any

from ingredientsbuddy.models import Ingredient
from ingredientsbuddy.parsing import ParsedIngredient


@dataclass(frozen=True)
class IngredientInfo:
    id: int
    canonical_name: str
    step: int | None
    role: str | None
    step_reason: str | None
    description: str | None
    source_materials: tuple[str, ...]
    allergens: tuple[str, ...]
    source_unclear: bool
    references: tuple[dict[str, Any], ...]
    status: str
    short_label: str | None = None  # plain-word job, e.g. "artificial sweetener"
    # `allergens` are the definite ones (shown as "contains"); these are possible ("may contain").
    allergens_possible: tuple[str, ...] = ()
    primary_function: str | None = None  # why food makers add it, e.g. "thickener_stabilizer"

    @classmethod
    def unresolvable(cls, name: str) -> "IngredientInfo":
        """Stand-in for a name we refuse to research: id 0 (no row), no step, status "unresolvable"."""
        return cls(
            id=0,
            canonical_name=name,
            step=None,
            role=None,
            step_reason=None,
            description=None,
            source_materials=(),
            allergens=(),
            source_unclear=False,
            references=(),
            status="unresolvable",
        )

    @classmethod
    def unchecked(cls, name: str) -> "IngredientInfo":
        """Stand-in for a name not in the database, from a submission not yet reviewed: id 0 (no row),
        no step, status "unchecked". It is researched only when the owner approves the submission."""
        return replace(cls.unresolvable(name), status="unchecked")

    @classmethod
    def from_orm(cls, ing: Ingredient) -> "IngredientInfo":
        return cls(
            id=ing.id,
            canonical_name=ing.canonical_name,
            step=ing.step,
            role=ing.default_role,
            step_reason=ing.step_reason,
            description=ing.description,
            source_materials=tuple(ing.source_materials or ()),
            allergens=tuple(ing.allergens or ()),
            source_unclear=bool(ing.source_unclear),
            references=tuple(ing.references or ()),
            status=ing.status,
            short_label=ing.short_label or None,  # "" = tried, no label
            allergens_possible=tuple(ing.allergens_possible or ()),
            primary_function=ing.primary_function,
        )


@dataclass(frozen=True)
class ResolvedItem:
    parsed: ParsedIngredient
    info: IngredientInfo
    weight: float
    role: str | None = None  # effective role: a category rule may override info.role
    role_reason: str | None = None  # e.g. "sodas rule" when an override applied
