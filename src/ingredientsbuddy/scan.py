"""Scan pipeline: barcode -> product -> parse -> resolve -> score -> NOVA -> compare -> allergens."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Literal

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy import tracing
from ingredientsbuddy.allergens import (
    AllergenReport,
    AllergenResult,
    check_allergens,
    label_texts_of,
)
from ingredientsbuddy.categories import (
    NutrientComparison,
    compare_nutrition,
    per_100g,
    pick_category,
    plausible,
)
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.fdc import FdcClient
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import IngredientDraft, LLMUnavailable, Usage
from ingredientsbuddy.models import Product, ProductIngredient, ProductIngredientSource
from ingredientsbuddy.off import OffClient, normalize_barcode, thread_key
from ingredientsbuddy.parsing import (
    MAX_INGREDIENTS,
    ParsedIngredient,
    allergen_statements,
    parse_ingredients,
)
from ingredientsbuddy.products import get_product
from ingredientsbuddy.sourcing import label_claims
from ingredientsbuddy.submissions import is_unreviewed
from ingredientsbuddy.scoring.engine import (
    CapItem,
    Rules,
    ScoreResult,
    ScoringItem,
    cap_weights,
    effective_role,
    leaf_weights,
    score_product,
)
from ingredientsbuddy.scoring.nova import NovaMarkers, estimate_nova
from ingredientsbuddy.types import IngredientInfo, ResolvedItem

log = logging.getLogger(__name__)

PROVISIONAL_NOTE = "Some ingredients are pending research; score is provisional"
WITHHELD_NOTE = "Score withheld: too many ingredients still being researched"
NO_COMPARISON_NOTE = "No comparison available for this product"
TRUNCATED_NOTE = "ingredient list truncated"
# Names past the research cap are never resolved: one "unchecked" entry stands for all of them.
TRUNCATED_UNCHECKED = f"items past {MAX_INGREDIENTS} (not checked)"
UNRESOLVABLE_NOTE = "Some ingredient names couldn't be recognised and were left out of the score."
UNCHECKED_NOTE = (
    "Some ingredient names aren't in our database yet and will be checked when this product is reviewed."
)
# Statuses of a stand-in with no step that is not waiting for research.
NOT_RESEARCHING = frozenset({"unresolvable", "unchecked"})
WITHHELD_UNRECOGNISED_NOTE = "Score withheld: too many ingredient names couldn't be recognised"
# Version of the code that builds a result from the rules. BUMP IT whenever allergens.py, parsing.py
# or the result-building logic here change: stored results carry it (with rules.version) in
# product.rules_version, so a bump makes every cached page rebuild on its next view.
RESULT_LOGIC_VERSION = "2"
NON_FOOD_CATEGORIES = frozenset({"en:pet-food", "en:cosmetics", "en:non-food-products"})
SUPPLEMENTS = "en:dietary-supplements"


def is_not_food(product: Product) -> bool:
    """Open Food Facts lists non-food too. Not food: a product_type other than "food", a non-food
    category, or a supplement with no other category. OFF files protein bars and some drinks under
    supplements as well as snacks or beverages; those are food (only the supplement tags are ignored).
    A product the owner approved as food (food_override) is always food."""
    if product.food_override:
        return False
    if product.product_type and product.product_type != "food":
        return True
    tags = set(product.off_categories or ())
    if not NON_FOOD_CATEGORIES.isdisjoint(tags):
        return True
    return SUPPLEMENTS in tags and all("supplement" in t for t in tags)


@dataclass
class ScanDeps:
    off: OffClient
    kb_factory: Callable[[Session], KnowledgeBase]
    rules: Rules
    markers: NovaMarkers
    fdc: FdcClient | None = None  # USDA FoodData Central; None when no API key is configured


@dataclass
class NotScorable:
    barcode: str
    reason: Literal["not_found", "no_ingredients", "invalid_barcode", "not_food"]


@dataclass
class ScanResult:
    barcode: str
    name: str | None
    brand: str | None
    category_label: str | None
    score: ScoreResult
    nova: int | None
    nova_estimated: bool
    items: list[ResolvedItem]
    comparisons: list[NutrientComparison]
    allergens: AllergenReport
    data_checked_at: datetime
    notes: list[str]
    image_url: str | None = None  # Open Food Facts front photo, as copied (shown only when safe)
    source: str = "off"  # product.source (results stored before USDA support are all off)
    unreviewed: bool = False  # a shopper's label submission the owner hasn't approved yet

    @property
    def pending(self) -> bool:
        return any(i.info.step is None and i.info.status not in NOT_RESEARCHING for i in self.items)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["data_checked_at"] = self.data_checked_at.isoformat()
        return json.loads(json.dumps(d))  # plain JSON: tuples become lists

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ScanResult:
        s = d["score"]
        score = ScoreResult(
            s["score"],
            s["raw"],
            s["provisional"],
            s["rules_version"],
            [(n, p) for n, p in s["contributions"]],
        )
        items = []
        for it in d["items"]:
            info = dict(it["info"])
            for key in ("source_materials", "allergens", "allergens_possible", "references"):
                if key in info:  # results stored before Task 18 have no allergens_possible
                    info[key] = tuple(info[key])
            items.append(
                ResolvedItem(
                    ParsedIngredient(**{**it["parsed"], "sub": ()}),
                    IngredientInfo(**info),
                    it["weight"],
                    it.get("role"),
                    it.get("role_reason"),
                )
            )
        a = d["allergens"]
        return cls(
            barcode=d["barcode"],
            name=d["name"],
            brand=d["brand"],
            category_label=d["category_label"],
            score=score,
            nova=d["nova"],
            nova_estimated=d["nova_estimated"],
            items=items,
            comparisons=[NutrientComparison(**c) for c in d["comparisons"]],
            allergens=AllergenReport(
                [AllergenResult(**r) for r in a["results"]], list(a["unchecked"])
            ),
            data_checked_at=datetime.fromisoformat(d["data_checked_at"]),
            notes=list(d["notes"]),
            image_url=d.get("image_url"),
            source=d.get("source", "off"),
            unreviewed=d.get("unreviewed", False),
        )


def result_version(rules: Rules) -> str:
    """What product.rules_version stores: the rules version plus RESULT_LOGIC_VERSION."""
    return f"{rules.version}+logic{RESULT_LOGIC_VERSION}"


def _rule_reason(tag: str | None) -> str | None:
    """'en:sodas' -> 'sodas rule': shown next to a role that a category rule set."""
    if tag is None:
        return None
    return f"{tag.split(':', 1)[-1].replace('-', ' ')} rule"


def panel_limits(product: Product, rules: Rules) -> dict[str, float]:
    """Per-100 g panel values that may cap ingredients (rules.nutrient_caps).

    A value of 0, or one below the US label rounding floor (rules.nutrient_label_floors, grams
    per serving) when the serving size is known, says only "less than the floor": it is skipped.
    """
    serving = float(product.serving_quantity) if product.serving_quantity is not None else None
    nutrients = {}
    for key in rules.nutrient_caps:
        value = per_100g(product.nutriments or {}, key, serving)
        if value is None or not plausible(key, value) or value <= 0:
            continue
        floor = rules.nutrient_label_floors.get(key)
        if floor is not None and serving and serving > 0 and value * serving / 100 < floor:
            continue
        nutrients[key] = value
    return nutrients


def _apply_nutrient_caps(leaves: list[ResolvedItem], product: Product, rules: Rules) -> list[ResolvedItem]:
    """Lower weights the nutrition panel rules out (scoring.engine.cap_weights)."""
    nutrients = panel_limits(product, rules)
    if not nutrients:
        return leaves
    weights = cap_weights(
        [
            CapItem((r.info.canonical_name, r.parsed.name), r.weight, r.parsed.minor, r.info.step is not None)
            for r in leaves
        ],
        nutrients,
        rules,
    )
    return [replace(r, weight=w) for r, w in zip(leaves, weights, strict=True)]


def build_result(
    session: Session, deps: ScanDeps, product: Product, save: bool = True
) -> ScanResult:
    """Score the product. save=False (a shopper's "score it anyway" before the owner approves)
    stores nothing about the product; ingredients it researches are still saved."""
    text = product.ingredients_text or ""
    parsed, truncated = parse_ingredients(text)
    # Only research is capped: allergen label text always comes from the full list.
    full = parse_ingredients(text, limit=sys.maxsize)[0] if truncated else parsed
    pairs = leaf_weights(parsed, deps.rules)
    tags = list(product.off_categories or [])
    avg = pick_category(session, tags)
    context = f"{product.name or ''} ({avg.label if avg else (tags[-1] if tags else '')})"
    kb = deps.kb_factory(session)
    # A shopper's submission the owner hasn't approved never adds to the ingredient database.
    unreviewed = is_unreviewed(session, product)
    kb.match_only = kb.match_only or unreviewed
    settings = get_settings()
    kb.limit_research(settings.scan_max_new_research, settings.scan_research_seconds)

    leaves = []
    for p, weight in pairs:
        info = kb.resolve(p.name, context).info
        role, rule_tag = effective_role([info.canonical_name, p.name], info.role, tags, deps.rules)
        leaves.append(ResolvedItem(p, info, weight, role, _rule_reason(rule_tag)))
    leaves = _apply_nutrient_caps(leaves, product, deps.rules)
    scoring = [
        ScoringItem(r.parsed.name, r.info.step, r.role, r.weight)  # type: ignore[arg-type]
        for r in leaves
    ]
    score = score_product(scoring, deps.rules)
    estimated = product.nova_group is None
    nova = product.nova_group or estimate_nova([r.parsed.name for r in leaves], deps.markers)

    comparisons = (
        compare_nutrition(
            product.nutriments or {}, product.serving_quantity, avg, settings.min_category_products
        )
        if avg
        else []
    )
    notes = []
    if truncated:
        notes.append(TRUNCATED_NOTE)
    researching = any(r.info.step is None and r.info.status not in NOT_RESEARCHING for r in leaves)
    if researching:
        notes.append(PROVISIONAL_NOTE)
    if any(r.info.status == "unresolvable" for r in leaves):
        notes.append(UNRESOLVABLE_NOTE)
    if any(r.info.status == "unchecked" for r in leaves):
        notes.append(UNCHECKED_NOTE)
    if leaves and score.score is None:
        notes.append(WITHHELD_NOTE if researching else WITHHELD_UNRECOGNISED_NOTE)
    if not comparisons:
        notes.append(NO_COMPARISON_NOTE)
    allergens = check_allergens(
        leaves,
        list(product.allergens_tags or []),
        list(product.traces_tags or []),
        label_texts=label_texts_of(full) + allergen_statements(text),
    )
    if truncated:
        allergens.unchecked.append(TRUNCATED_UNCHECKED)

    result = ScanResult(
        barcode=product.barcode,
        name=product.name,
        brand=product.brand,
        category_label=avg.label if avg else None,
        score=score,
        nova=nova,
        nova_estimated=estimated,
        items=leaves,
        comparisons=comparisons,
        allergens=allergens,
        data_checked_at=product.fetched_at,
        notes=notes,
        image_url=product.image_url,
        source=product.source,
        unreviewed=unreviewed,
    )
    if not save:
        return result
    # Replace this product's rows. ON CONFLICT DO NOTHING lets two concurrent builds of the
    # same product both succeed (the second insert waits for the first, then skips).
    session.execute(delete(ProductIngredient).where(ProductIngredient.barcode == product.barcode))
    ids = list(dict.fromkeys(r.info.id for r in leaves if r.info.status not in NOT_RESEARCHING))
    if ids:
        session.execute(
            insert(ProductIngredient)
            .values([{"barcode": product.barcode, "ingredient_id": i} for i in ids])
            .on_conflict_do_nothing()
        )
    # Label claims follow the label text; web claims are left alone.
    session.execute(
        delete(ProductIngredientSource).where(
            ProductIngredientSource.barcode == product.barcode, ProductIngredientSource.evidence == "label"
        )
    )
    claims = label_claims(leaves)
    if claims:
        session.execute(
            insert(ProductIngredientSource).values([{"barcode": product.barcode, **c} for c in claims])
        )
        # Imported here: source_checks imports this module (ScanResult).
        from ingredientsbuddy.source_checks import flag_label_disagreements

        flag_label_disagreements(session, product.barcode, claims)
    product.result = result.to_json()
    product.rules_version = result_version(deps.rules)
    session.commit()
    return result


def _stored_result(product: Product, deps: ScanDeps) -> ScanResult | None:
    """The saved result when it is current and complete; None means it must be rebuilt.

    A stored result that no longer deserializes (older shape, damaged JSON) counts as missing.
    """
    if not product.result or product.rules_version != result_version(deps.rules):
        return None
    try:
        stored = ScanResult.from_json(product.result)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return None if stored.pending else stored


def has_cached_result(session: Session, deps: ScanDeps, code: str, now: datetime) -> bool:
    """True when run_scan(code) would answer from our own database, with no outside calls."""
    try:
        candidates = normalize_barcode(code)
    except ValueError:
        return False
    product = session.scalars(select(Product).where(Product.barcode.in_(candidates))).first()
    if product is None or not product.ingredients_text:
        return False
    if now - product.fetched_at > timedelta(days=get_settings().refresh_days):
        return False
    return _stored_result(product, deps) is not None


SOURCE_NAMES = {"off": "Open Food Facts", "usda": "USDA", "off+usda": "Open Food Facts + USDA",
                "user": "label photo", "off+user": "Open Food Facts + label photo"}


def _scan_outputs(result: ScanResult | NotScorable) -> dict[str, Any]:
    """What a scan trace records: the product facts behind the score, including a name and brand
    a shopper confirmed from a label photo (package text, not personal data)."""
    if isinstance(result, NotScorable):
        return {"outcome": result.reason}
    out: dict[str, Any] = {
        "outcome": "scored",
        "source": SOURCE_NAMES.get(result.source, result.source),
        "score": result.score.score,
        "provisional": result.score.provisional,
        "nova": result.nova,
        "ingredients": len(result.items),
        "not_yet_checked": sum(1 for i in result.items if i.info.step is None),
        "category": result.category_label,
        "name": result.name,
        "brand": result.brand,
    }
    return out


def score_anyway(session: Session, deps: ScanDeps, code: str) -> ScanResult | None:
    """A provisional, unsaved score for a not-food product with ingredients; None when there is none."""
    product = session.get(Product, code)
    if product is None or not product.ingredients_text or not is_not_food(product):
        return None
    return build_result(session, deps, product, save=False)


@tracing.traced(
    "scan",
    inputs=lambda session, deps, code, now, **_: {"code": code},
    thread=lambda session, deps, code, now, **_: thread_key(code),
    outputs=_scan_outputs,
)
def run_scan(
    session: Session, deps: ScanDeps, code: str, now: datetime, *, scanned: bool = True
) -> ScanResult | NotScorable:
    """`scanned=False` is a page view: it does not move the product up Recent scans."""
    try:
        normalize_barcode(code)
    except ValueError:
        return NotScorable(code, "invalid_barcode")
    lookup = get_product(session, deps.off, code, now, fdc=deps.fdc, scanned=scanned)
    tracing.note(lookup=lookup.status)  # cached = answered from our database, no outside call
    if lookup.product is not None and is_not_food(lookup.product):
        lookup.product.result = None  # a result saved before we knew it was not food must not linger
        lookup.product.rules_version = None
        session.commit()
        return NotScorable(code, "not_food")
    if lookup.product is None or lookup.status in ("not_found", "no_ingredients"):
        reason = "not_found" if lookup.product is None else "no_ingredients"
        return NotScorable(code, reason)
    product = lookup.product
    if lookup.status == "cached":
        stored = _stored_result(product, deps)
        if stored is not None:
            return stored
    return build_result(session, deps, product)


class _NoLLM:
    def research(self, name: str) -> tuple[IngredientDraft | None, Usage]:
        raise LLMUnavailable("rescoring never calls the LLM")

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        raise LLMUnavailable("rescoring never calls the LLM")


class _ZeroBudget:
    def can_spend(self) -> bool:
        return False

    def record(self, usage: Usage) -> float:
        return 0.0


def _rescore(session: Session, deps: ScanDeps, products: list[Product]) -> int:
    def offline_kb(s: Session) -> KnowledgeBase:
        kb = deps.kb_factory(s)
        kb.llm, kb.budget = _NoLLM(), _ZeroBudget()
        return kb

    offline = ScanDeps(deps.off, offline_kb, deps.rules, deps.markers, deps.fdc)
    done = 0
    for product in products:
        if is_not_food(product):
            continue
        barcode = product.barcode
        try:
            build_result(session, offline, product)
        except Exception:  # one bad product must not stop the rest
            session.rollback()
            log.exception("rescoring %s failed; skipped", barcode)
            continue
        done += 1
    return done


def rescore_products_with(session: Session, deps: ScanDeps, ingredient_id: int) -> int:
    products = session.scalars(
        select(Product)
        .join(ProductIngredient, ProductIngredient.barcode == Product.barcode)
        .where(ProductIngredient.ingredient_id == ingredient_id)
        .order_by(Product.barcode)
    ).all()
    return _rescore(session, deps, list(products))


def rescore_all(session: Session, deps: ScanDeps) -> int:
    products = session.scalars(
        select(Product).where(Product.ingredients_text.is_not(None)).order_by(Product.barcode)
    ).all()
    return _rescore(session, deps, list(products))
