import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import Settings
from ingredientsbuddy.embeddings import Embedder
from ingredientsbuddy.llm import Budget, IngredientDraft, IngredientLLM, LLMUnavailable, Reference, Usage
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.references import cfr_references
from ingredientsbuddy.scoring.engine import Rules, load_rules, role_for_function
from ingredientsbuddy.parsing import is_plausible_name, normalize_name
from ingredientsbuddy.types import IngredientInfo

log = logging.getLogger(__name__)

How = Literal["exact", "vector", "confirmed", "new", "pending", "unresolvable", "unchecked"]

# Words naming a raw material or an allergen. Embeddings rate "modified wheat starch" and
# "modified corn starch" as near-identical; two names that differ in any of these words are
# never auto-accepted as the same ingredient, only after the Haiku check.
SOURCE_WORDS = frozenset(
    """
    wheat corn maize soy soya soybean potato rice tapioca cassava oat barley rye spelt pea
    chickpea lentil bean canola rapeseed sunflower safflower cottonseed palm coconut olive
    peanut almond cashew walnut pecan hazelnut pistachio macadamia sesame milk whey casein
    lactose butter cream cheese egg fish shellfish shrimp crab beet cane sugarcane beef pork
    chicken gelatin nut lobster prawn crawfish anchovy tuna salmon cod durum semolina farina
    kamut triticale bulgur ghee yogurt buttermilk brazil
    """.split()
)
_WORD_RE = re.compile(r"[a-z]+")


def _source_words(name: str) -> frozenset[str]:
    words = set()
    for w in _WORD_RE.findall(name.lower()):
        for form in (w, w.removesuffix("s"), w.removesuffix("es")):
            if form in SOURCE_WORDS:
                words.add(form)
                break
    return frozenset(words)


def source_words_differ(a: str, b: str) -> bool:
    return _source_words(a) != _source_words(b)


@dataclass
class Resolution:
    info: IngredientInfo
    how: How


class KnowledgeBase:
    def __init__(
        self,
        session: Session,
        embedder: Embedder,
        llm: IngredientLLM,
        budget: Budget,
        settings: Settings,
        verifier: Callable[[list[Reference]], list[Reference]] | None = None,
        rules: Rules | None = None,
    ) -> None:
        self.session = session
        self.embedder = embedder
        self.llm = llm
        self.budget = budget
        self.settings = settings
        self.verifier = verifier
        self.rules = rules or load_rules()  # role_by_function turns a draft's function into its role
        self._research_left: int | None = None
        self._research_deadline: float | None = None
        # Match-only (a shopper's submission not yet reviewed): known names only; nothing is
        # researched, confirmed, created or aliased, and times_seen is left alone.
        self.match_only = False

    def limit_research(self, max_new: int, seconds: float) -> None:
        """Cap new LLM research from now on: at most `max_new` calls, none started after `seconds`.

        Names past the cap become pending_research rows that retry_pending fills later.
        """
        self._research_left = max_new
        self._research_deadline = time.monotonic() + seconds

    def _may_research(self) -> bool:
        if self._research_left is not None and self._research_left <= 0:
            return False
        if self._research_deadline is not None and time.monotonic() >= self._research_deadline:
            return False
        return self.budget.can_spend()

    # -- public API ---------------------------------------------------------

    def resolve(self, name: str, context: str) -> Resolution:
        """Find or create the ingredient for `name`.

        `context` (the product the name came from) is accepted from scans but deliberately never
        sent to research: the stored ingredient is shared by every product.

        Transaction behavior: resolve owns a unit of work on the caller's session and
        COMMITS it before returning (the advisory lock and new rows must become visible
        to concurrent resolvers). Any uncommitted work on the session is committed too.
        On an exception the session is rolled back and the exception re-raised.

        A name that is too long, has no letters or has odd characters is never researched or
        stored: it comes back with status "unresolvable" and no step (scored as unknown).
        """
        normalized = normalize_name(name)
        if not is_plausible_name(normalized):
            return Resolution(IngredientInfo.unresolvable(normalized), "unresolvable")
        try:
            resolution = self._resolve(normalized)
            self.session.commit()
            return resolution
        except Exception:
            self.session.rollback()
            raise

    def store_draft(self, draft: IngredientDraft, original_name: str) -> Ingredient:
        """Upsert by canonical name, fill the research fields, add aliases. Does not commit.

        An existing row that is not pending_research ("ai" or "reviewed") is never
        overwritten: only the aliases are added.
        """
        canonical = normalize_name(draft.canonical_name)
        ing = self.session.scalar(select(Ingredient).where(Ingredient.canonical_name == canonical))
        if ing is None:
            ing = Ingredient(canonical_name=canonical, status="ai")
            self.session.add(ing)
        if ing.status == "pending_research" or ing.id is None:
            self._fill(ing, draft)
        self.session.flush()
        self._add_aliases(ing, [original_name, canonical, *draft.aliases])
        return ing

    def mark_pending(self, name: str) -> Ingredient | None:
        """Create (or find) a pending_research row for `name` so retry_pending picks it up. Does not commit.

        Returns None (and stores nothing) for an implausible name.
        """
        normalized = normalize_name(name)
        if not is_plausible_name(normalized):
            return None
        return self._create_pending(normalized, self.embedder.embed([normalized])[0])

    def add_aliases(self, ingredient: Ingredient, names: list[str]) -> None:
        """Add every new name (normalized, embedded in one call) as an alias of `ingredient`. Does not commit.

        Names already an alias of any ingredient are skipped.
        """
        self._add_aliases(ingredient, names)

    def add_alias(self, ingredient: Ingredient, name: str) -> bool:
        """Add `name` (normalized, embedded) as an alias of `ingredient`. Does not commit.

        Returns False when the name is empty or already an alias (of any ingredient).
        """
        before = self.session.scalar(
            select(IngredientAlias.id).where(IngredientAlias.name == normalize_name(name))
        )
        self._add_aliases(ingredient, [name])
        return before is None and bool(normalize_name(name))

    def retry_pending(self, limit: int) -> int:
        """Research pending_research rows (oldest first), filling each row in place.

        Stops early when the budget runs out. Returns the number of rows filled.
        """
        pending = self.session.scalars(
            select(Ingredient)
            .where(Ingredient.status == "pending_research")
            .order_by(Ingredient.created_at, Ingredient.id)
            .limit(limit)
        ).all()
        filled = 0
        for ing in pending:
            if not is_plausible_name(ing.canonical_name):
                continue  # never researched
            if not self.budget.can_spend():
                break
            try:
                draft = self._research(ing.canonical_name)
            except LLMUnavailable:
                break
            except Exception:
                self.session.rollback()
                raise
            if draft is None:
                continue
            new_name = normalize_name(draft.canonical_name)
            taken = self.session.scalar(
                select(Ingredient.id).where(
                    Ingredient.canonical_name == new_name, Ingredient.id != ing.id
                )
            )
            self._fill(ing, draft)
            if taken is None:
                ing.canonical_name = new_name
            self.session.flush()
            self._add_aliases(ing, [ing.canonical_name, new_name, *draft.aliases])
            self.session.commit()
            filled += 1
        return filled

    def backfill_labels(self, limit: int, rescore: Callable[[int], object] | None = None) -> int:
        """Research the short label of "ai" rows that lack one; only the label is written.

        Reviewed rows are skipped: an AI label never appears under a "reviewed" badge (the owner
        can type one on the admin page). A refused or empty answer stores "" (tried, no label)
        so later runs never pay for that row again; "" is shown and exported as no label.
        Rows are taken oldest first, at most `limit`. Stops early when the budget runs out or
        the LLM is unavailable. After each label is stored, `rescore(ingredient_id)` (the CLI
        passes scan.rescore_products_with, the no-LLM path) rebuilds the products using that
        row, so their stored results show the label. Returns rows labelled.
        """
        rows = self.session.scalars(
            select(Ingredient)
            .where(Ingredient.short_label.is_(None), Ingredient.status == "ai")
            .order_by(Ingredient.created_at, Ingredient.id)
            .limit(limit)
        ).all()
        labelled = 0
        for ing in rows:
            if not self.budget.can_spend():
                break
            try:
                draft = self._research(ing.canonical_name)
            except LLMUnavailable:
                break
            ing.short_label = draft.short_label if draft is not None else ""
            self.session.commit()
            if ing.short_label:
                labelled += 1
                if rescore is not None:
                    rescore(ing.id)
        return labelled

    # -- resolution steps ---------------------------------------------------

    def _match_only(self, name: str) -> Resolution:
        ing = self._by_alias(name)
        if ing is not None:
            return Resolution(IngredientInfo.from_orm(ing), "exact")
        hit = self._nearest(self.embedder.embed([name])[0])
        if hit is not None:
            ing, alias, similarity = hit
            if similarity >= self.settings.vector_accept and not source_words_differ(name, alias):
                return Resolution(IngredientInfo.from_orm(ing), "vector")
        return Resolution(IngredientInfo.unchecked(name), "unchecked")

    def _resolve(self, name: str) -> Resolution:
        if self.match_only:
            return self._match_only(name)
        ing = self._by_alias(name)
        if ing is not None:
            return self._seen(ing, "exact")

        vector = self.embedder.embed([name])[0]
        hit = self._nearest(vector)
        if hit is not None:
            ing, alias, similarity = hit
            if similarity >= self.settings.vector_accept and not source_words_differ(name, alias):
                self._add_alias(ing, name, vector)
                return self._seen(ing, "vector")
            # The Haiku check never sees names that differ in a source word either: a wrong "same"
            # would merge "lecithin" into "soy lecithin" and change the allergen output.
            if similarity >= self.settings.vector_borderline and not source_words_differ(name, alias):
                same, usage = self._confirm(name, ing)
                if same:
                    self._add_alias(ing, name, vector)
                    resolution = self._seen(ing, "confirmed")
                    # Spend last, as on the research path: the ai_spend row lock is always taken
                    # after alias/ingredient row locks, so two resolvers cannot deadlock.
                    self._record_safely(usage)
                    return resolution
                self._record_safely(usage)

        # End the alias-check transaction first: its spend row (ai_spend) must never stay locked
        # while this request waits for the name lock below.
        self.session.commit()
        # The name lock is held through the research call, so concurrent first scans of one name
        # pay for it once (the second finds the alias after the wait). The scan client's short
        # timeout and no retries (Settings.scan_llm_timeout_s) bound how long it holds a connection.
        self.session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:name))"), {"name": name})
        ing = self._by_alias(name)  # another resolver may have finished while we waited
        if ing is not None:
            return self._seen(ing, "exact")

        draft, usage = None, None
        if self._may_research():
            if self._research_left is not None:
                self._research_left -= 1
            try:
                draft, usage = self.llm.research(name)
            except LLMUnavailable:
                pass
        ing = self._create_pending(name, vector) if draft is None else self.store_draft(draft, name)
        if usage is not None:
            self._record_safely(usage)  # last, just before resolve commits: the ai_spend row is held briefly
        return self._seen(ing, "pending" if draft is None else "new")

    def _record_safely(self, usage: Usage | None) -> None:
        """Record spend inside a savepoint; a database failure is logged, not raised, so a paid
        draft is kept.

        With the scan path's Budget (own_session=False) the spend commits with the draft on this
        same connection; a database failure only under-counts today's spend by this one call.
        Anything else (e.g. a model with no price, KeyError from cost_of) propagates: swallowing a
        failure that repeats on every call would silently switch off the daily spend ceiling.
        """
        if usage is None:
            return
        try:
            with self.session.begin_nested():
                self.budget.record(usage)
        except (SQLAlchemyError, TimeoutError):
            log.exception("recording AI spend failed; the result is kept and today's spend is under-counted")

    def _research(self, name: str) -> IngredientDraft | None:
        """Raises LLMUnavailable; returns None when the model refused."""
        draft, usage = self.llm.research(name)
        self.budget.record(usage)
        return draft

    def _confirm(self, name: str, candidate: Ingredient) -> tuple[bool, Usage | None]:
        """(same?, usage to record); the caller records it after its own row writes."""
        if not self.budget.can_spend():
            return False, None
        try:
            return self.llm.same_ingredient(name, candidate.canonical_name)
        except LLMUnavailable:
            return False, None

    # -- storage helpers ----------------------------------------------------

    def _by_alias(self, name: str) -> Ingredient | None:
        return self.session.scalar(
            select(Ingredient)
            .join(IngredientAlias, IngredientAlias.ingredient_id == Ingredient.id)
            .where(IngredientAlias.name == name)
        )

    def _nearest(self, vector: list[float]) -> tuple[Ingredient, str, float] | None:
        """(ingredient, matched alias name, cosine similarity) of the closest alias."""
        distance = IngredientAlias.embedding.cosine_distance(vector)
        row = self.session.execute(
            select(IngredientAlias.ingredient_id, IngredientAlias.name, distance.label("distance"))
            .where(IngredientAlias.embedding.is_not(None))
            .order_by(distance)
            .limit(1)
        ).first()
        if row is None:
            return None
        ing = self.session.get(Ingredient, row.ingredient_id)
        assert ing is not None
        return ing, row.name, 1.0 - float(row.distance)

    def _add_alias(self, ing: Ingredient, name: str, vector: list[float]) -> None:
        self.session.execute(
            insert(IngredientAlias)
            .values(ingredient_id=ing.id, name=name, embedding=vector)
            .on_conflict_do_nothing(index_elements=["name"])
        )

    def _add_aliases(self, ing: Ingredient, names: list[str]) -> None:
        wanted = list(dict.fromkeys(n for n in map(normalize_name, names) if n))
        existing = set(
            self.session.scalars(
                select(IngredientAlias.name).where(IngredientAlias.name.in_(wanted))
            )
        )
        fresh = [n for n in wanted if n not in existing]
        for alias, vector in zip(fresh, self.embedder.embed(fresh), strict=True):
            self._add_alias(ing, alias, vector)

    def _create_pending(self, name: str, vector: list[float]) -> Ingredient:
        ing = self.session.scalar(select(Ingredient).where(Ingredient.canonical_name == name))
        if ing is None:
            ing = Ingredient(canonical_name=name, status="pending_research")
            self.session.add(ing)
            self.session.flush()
        self._add_alias(ing, name, vector)
        return ing

    def _seen(self, ing: Ingredient, how: How) -> Resolution:
        self.session.flush()
        self.session.execute(
            update(Ingredient).where(Ingredient.id == ing.id).values(times_seen=Ingredient.times_seen + 1)
        )
        self.session.refresh(ing)
        return Resolution(IngredientInfo.from_orm(ing), how)

    def _fill(self, ing: Ingredient, draft: IngredientDraft) -> None:
        ing.short_label = draft.short_label or None
        ing.step = draft.step
        ing.primary_function = draft.primary_function
        ing.default_role = role_for_function(draft.primary_function, self.rules)
        ing.step_reason = draft.step_reason
        ing.description = draft.description
        ing.source_materials = list(draft.source_materials)
        ing.allergens = list(draft.allergens_definite)
        ing.allergens_possible = list(draft.allergens_possible)
        ing.source_unclear = draft.source_unclear
        refs: list[Reference] = list(cfr_references(draft.cfr_sections))  # built in code, never model URLs
        if self.verifier is not None:
            refs = self.verifier(refs)  # drops dead links
        ing.references = [r.model_dump() for r in refs]
        ing.status = "ai"
        # Only a dual-research draft (research.ReviewedDraft) carries a note; a single model's never does.
        note = getattr(draft, "review_note", None)
        ing.needs_review = bool(note)
        ing.review_note = note or None
