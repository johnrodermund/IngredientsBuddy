"""Code checks on a research draft: each one is a research mistake we have seen before (checks-v1).

Every check is a pure function `(label name, draft) -> failure message | None`. The messages are
written for the model: on a retry, `CheckedResearchLLM` sends them back with the previous answer.
Sources: docs/reviews/2026-11-25-research-pipeline-review.md and the rules in
prompts/research_system.md. Checks only ever cause a retry or a review note; they never change
or remove an allergen.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from ingredientsbuddy.allergens import allergen_words
from ingredientsbuddy.llm import IngredientDraft

log = logging.getLogger(__name__)

CHECKS_VERSION = "checks-v1"
CRASHED = "check crashed: "

# The prompt's own "source_unclear is false" examples (research_system.md, "Sources").
NEVER_UNCLEAR = frozenset({
    "water", "salt", "sea salt", "baking soda", "sodium bicarbonate", "calcium carbonate", "iron oxide",
    "aspartame", "niacin", "sodium benzoate", "propylene glycol", "citric acid", "lactic acid",
    "xanthan gum", "msg", "monosodium glutamate", "ascorbic acid", "cellulose", "pectin",
    "soy lecithin", "cane sugar", "wheat starch", "corn syrup",
})

Check = Callable[[str, IngredientDraft | None], str | None]


def _flagged(draft: IngredientDraft) -> set[str]:
    return set(draft.allergens_definite) | set(draft.allergens_possible)


def answered(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None:
        return "No usable answer: the reply was refused, cut off, or did not match the schema. Answer with every field."
    return None


def keeps_source_words(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None:
        return None
    kept = allergen_words(draft.canonical_name)
    dropped = [word for key, word in allergen_words(name).items() if key not in kept]
    if dropped:
        return (f"canonical_name {draft.canonical_name!r} drops the source word(s) {', '.join(dropped)} "
                f"from the label name {name!r}. Keep source words in canonical_name.")
    return None


def name_allergens_flagged(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None:
        return None
    missing = {key: word for key, word in allergen_words(name).items() if key not in _flagged(draft)}
    if missing:
        listed = ", ".join(f"{key} (from {word!r})" for key, word in missing.items())
        return (f"The label name {name!r} names an allergen source, but these keys are in neither "
                f"allergens_definite nor allergens_possible: {listed}.")
    return None


def source_allergens_flagged(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None:
        return None
    flagged = _flagged(draft)
    missing = []
    for source in draft.source_materials:
        keys = [k for k in allergen_words(source) if k not in flagged]
        if keys:
            missing.append(f"source {source!r}: {', '.join(keys)}")
    if missing:
        return ("source_materials list allergen sources that are in neither allergens_definite nor "
                f"allergens_possible: {'; '.join(missing)}.")
    return None


def wheat_brings_gluten(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None:
        return None
    if "wheat" in draft.allergens_definite and "gluten" not in draft.allergens_definite:
        return "wheat is in allergens_definite but gluten is not. Wheat always brings gluten."
    if "wheat" in draft.allergens_possible and "gluten" not in _flagged(draft):
        return "wheat is in allergens_possible but gluten is in neither list. Wheat always brings gluten."
    return None


def unclear_has_no_definite(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None or not draft.source_unclear:
        return None
    sources = [allergen_words(s) for s in draft.source_materials]
    wrong = [k for k in draft.allergens_definite if not sources or not all(k in found for found in sources)]
    if wrong:
        return (f"source_unclear is true, so allergens_definite may only hold keys every listed source "
                f"carries, but {', '.join(wrong)} is not carried by every source in "
                f"{draft.source_materials}. Move it to allergens_possible.")
    return None


def unclear_only_when_several_sources(name: str, draft: IngredientDraft | None) -> str | None:
    if draft is None or not draft.source_unclear:
        return None
    if " ".join(name.lower().split()) in NEVER_UNCLEAR:
        return (f"source_unclear is true for {name!r}, which the rules name as false (a mineral, a synthetic "
                "chemical, a fermentation product or a name that states its source).")
    if len(draft.source_materials) == 1:
        return (f"source_unclear is true but only one source is listed ({draft.source_materials[0]!r}). "
                "It needs two or more common US sources that differ in a way that matters.")
    return None


CHECKS: tuple[Check, ...] = (
    answered,
    keeps_source_words,
    name_allergens_flagged,
    source_allergens_flagged,
    wheat_brings_gluten,
    unclear_has_no_definite,
    unclear_only_when_several_sources,
)


def run_checks(name: str, draft: IngredientDraft | None) -> dict[str, str | None]:
    """Every check's result by name: None when it passed, else its message. Never raises."""
    results: dict[str, str | None] = {}
    for check in CHECKS:
        try:
            results[check.__name__] = check(name, draft)
        except Exception as exc:  # a bug in a check must never break research
            log.warning("research check %s crashed", check.__name__, exc_info=True)
            results[check.__name__] = f"{CRASHED}{type(exc).__name__}"
    return results


def failures(results: dict[str, str | None]) -> dict[str, str]:
    """The failed checks and their messages (a crashed check is our bug, not the model's: left out)."""
    return {k: v for k, v in results.items() if v is not None and not v.startswith(CRASHED)}
