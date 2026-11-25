from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import Settings
from ingredientsbuddy.embeddings import Embedder
from ingredientsbuddy.llm import Budget, IngredientDraft, IngredientLLM, LLMUnavailable, Reference
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.parsing import is_plausible_name, normalize_name
from ingredientsbuddy.types import IngredientInfo

How = Literal["exact", "vector", "confirmed", "new", "pending", "unresolvable"]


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
    ) -> None:
        self.session = session
        self.embedder = embedder
        self.llm = llm
        self.budget = budget
        self.settings = settings
        self.verifier = verifier

    # -- public API ---------------------------------------------------------

    def resolve(self, name: str, context: str) -> Resolution:
        """Find or create the ingredient for `name`.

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
            resolution = self._resolve(normalized, context)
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
                draft = self._research(ing.canonical_name, "")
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

    # -- resolution steps ---------------------------------------------------

    def _resolve(self, name: str, context: str) -> Resolution:
        ing = self._by_alias(name)
        if ing is not None:
            return self._seen(ing, "exact")

        vector = self.embedder.embed([name])[0]
        hit = self._nearest(vector)
        if hit is not None:
            ing, similarity = hit
            if similarity >= self.settings.vector_accept:
                self._add_alias(ing, name, vector)
                return self._seen(ing, "vector")
            if similarity >= self.settings.vector_borderline and self._confirm(name, ing):
                self._add_alias(ing, name, vector)
                return self._seen(ing, "confirmed")

        self.session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:name))"), {"name": name})
        ing = self._by_alias(name)  # another resolver may have finished while we waited
        if ing is not None:
            return self._seen(ing, "exact")

        draft = self._research_or_none(name, context) if self.budget.can_spend() else None
        if draft is None:
            ing = self._create_pending(name, vector)
            return self._seen(ing, "pending")
        ing = self.store_draft(draft, name)
        return self._seen(ing, "new")

    def _research(self, name: str, context: str) -> IngredientDraft | None:
        """Raises LLMUnavailable; returns None when the model refused."""
        draft, usage = self.llm.research(name, context)
        self.budget.record(usage)
        return draft

    def _research_or_none(self, name: str, context: str) -> IngredientDraft | None:
        try:
            return self._research(name, context)
        except LLMUnavailable:
            return None

    def _confirm(self, name: str, candidate: Ingredient) -> bool:
        if not self.budget.can_spend():
            return False
        try:
            same, usage = self.llm.same_ingredient(name, candidate.canonical_name)
        except LLMUnavailable:
            return False
        self.budget.record(usage)
        return same

    # -- storage helpers ----------------------------------------------------

    def _by_alias(self, name: str) -> Ingredient | None:
        return self.session.scalar(
            select(Ingredient)
            .join(IngredientAlias, IngredientAlias.ingredient_id == Ingredient.id)
            .where(IngredientAlias.name == name)
        )

    def _nearest(self, vector: list[float]) -> tuple[Ingredient, float] | None:
        distance = IngredientAlias.embedding.cosine_distance(vector)
        row = self.session.execute(
            select(IngredientAlias.ingredient_id, distance.label("distance"))
            .where(IngredientAlias.embedding.is_not(None))
            .order_by(distance)
            .limit(1)
        ).first()
        if row is None:
            return None
        ing = self.session.get(Ingredient, row.ingredient_id)
        assert ing is not None
        return ing, 1.0 - float(row.distance)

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
        ing.step = draft.step
        ing.default_role = draft.default_role
        ing.step_reason = draft.step_reason
        ing.description = draft.description
        ing.source_materials = list(draft.source_materials)
        ing.allergens = list(draft.allergens)
        ing.source_unclear = draft.source_unclear
        refs = list(draft.references)
        if self.verifier is not None:
            refs = self.verifier(refs)  # drops invented or dead links
        ing.references = [r.model_dump() for r in refs]
        ing.status = "ai"
