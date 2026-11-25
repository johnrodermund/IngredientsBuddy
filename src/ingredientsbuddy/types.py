from dataclasses import dataclass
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
        )


@dataclass(frozen=True)
class ResolvedItem:
    parsed: ParsedIngredient
    info: IngredientInfo
    weight: float
