"""The research setup the owner chose (Task 19, 2026-11-26).

- Production (scans, retry-pending, `ib research`, backfill-labels) uses one model,
  `Settings.research_model`, built by `make_research_llm`.
- `production_research_llm` wraps that model in `CheckedResearchLLM` (Settings.research_checks):
  code checks on every draft, and in "retry" mode one retry with the failures (the eval-feedback
  experiment, docs/superpowers/specs/2026-12-02-research-eval-feedback-design.md).
- `ib seed` asks two models about every name through `DualResearchLLM`: the primary's draft is
  stored, the second model's allergens are added as "possible", and any disagreement is written as
  a review note so the name lands on the admin review list.
"""

import contextvars
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ingredientsbuddy import tracing
from ingredientsbuddy.budget import cost_of
from ingredientsbuddy.checks import CHECKS_VERSION, failures, run_checks
from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import (
    ClaudeIngredientLLM,
    IngredientDraft,
    IngredientLLM,
    LLMUnavailable,
    Usage,
    combine_usages,
)
from ingredientsbuddy.scoring.engine import Rules, load_rules, role_for_function

REVIEW_NOTE_MAX = 500
# The live experiment's name on every checked-research trace; bump it when the checks or the retry change.
EXPERIMENT = "eval-feedback-v1"
SECOND_NO_ANSWER = "second model gave no answer"
PRIMARY_NO_ANSWER = "primary model gave no answer"
# `ib seed` stops once one model has been unavailable this many calls in a row (seeding.run_direct).
MAX_CONSECUTIVE_UNAVAILABLE = 10


def api_key_env(model_id: str) -> str:
    """The environment variable holding the API key a research model needs."""
    if model_id.startswith("gpt-"):
        return "OPENAI_API_KEY"
    if model_id.startswith("claude-"):
        return "ANTHROPIC_API_KEY"
    raise ValueError(f"unknown research model {model_id!r}: expected a gpt-* or claude-* id")


def make_research_llm(
    settings: Settings, model_id: str, timeout: float | None = None, max_retries: int | None = None
) -> Any:
    """The research client for a model id: OpenAI (medium effort) for gpt-*, Claude for claude-*.

    Without `timeout` / `max_retries` the long settings apply (retry-pending, seeding); the scan
    path passes Settings.scan_llm_timeout_s and no retries (web.app.default_llm).
    """
    if model_id.startswith("gpt-"):
        from ingredientsbuddy.llm_openai import OpenAIIngredientLLM  # only OpenAI setups import openai

        return OpenAIIngredientLLM(model_id, "medium", settings, timeout=timeout, max_retries=max_retries)
    if model_id.startswith("claude-"):
        return ClaudeIngredientLLM(settings, model_id=model_id, timeout=timeout, max_retries=max_retries)
    raise ValueError(f"unknown research model {model_id!r}: expected a gpt-* or claude-* id")


class ReviewedDraft(IngredientDraft):
    """A dual-research draft: the merged draft plus the disagreement note (None when both agree)."""

    review_note: str | None = None


def model_label(llm: Any, fallback: str) -> str:
    """A short name for notes: "gpt-6-luna" -> "luna", "claude-haiku-5-5" -> "haiku"."""
    model = getattr(llm, "model_id", None) or getattr(llm, "model", None)
    if not isinstance(model, str):
        return fallback
    words = [w for w in model.split("-") if w.isalpha() and w not in ("gpt", "claude")]
    return words[0] if words else model


def _flagged(draft: IngredientDraft) -> set[str]:
    return set(draft.allergens_definite) | set(draft.allergens_possible)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _truncate(note: str) -> str:
    return note if len(note) <= REVIEW_NOTE_MAX else note[: REVIEW_NOTE_MAX - 3] + "..."


class DualResearchLLM:
    """IngredientLLM that researches every name with two models at once (seeding only).

    The stored draft is the primary's, with allergens merged: definite stays the primary's
    definite list; possible becomes the primary's possible plus everything the second model flags
    (definite or possible), minus definite. A second-model allergen is therefore never "contains".
    Disagreements on step, derived role, source_unclear or the flagged allergen set become the
    draft's review note. One draft only: stored with a "gave no answer" note. No draft: None (the
    name becomes pending). The usage covers both calls; same_ingredient goes to the primary.
    """

    def __init__(self, primary: IngredientLLM, second: IngredientLLM, rules: Rules | None = None) -> None:
        self.primary = primary
        self.second = second
        self.rules = rules or load_rules()
        self.primary_label = model_label(primary, "primary")
        self.second_label = model_label(second, "second")
        if self.primary_label == self.second_label:
            self.primary_label, self.second_label = "primary", "second"
        # Calls in a row (in completion order) each model was unavailable for; reset by any answer.
        self.unavailable_streak = {self.primary_label: 0, self.second_label: 0}
        self._lock = threading.Lock()

    def down_model(self, limit: int) -> str | None:
        """The label of a model unavailable for at least `limit` calls in a row, else None."""
        with self._lock:
            return next((label for label, n in self.unavailable_streak.items() if n >= limit), None)

    @tracing.traced("dual research", inputs=lambda self, name: {"name": name})
    def research(self, name: str) -> tuple[ReviewedDraft | None, Usage]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            # Each call runs in a copy of this context, so a trace's two model calls nest under it.
            futures = (
                pool.submit(contextvars.copy_context().run, self.primary.research, name),
                pool.submit(contextvars.copy_context().run, self.second.research, name),
            )
            results = [_outcome(f) for f in futures]
        (p_draft, p_usage), (s_draft, s_usage) = results
        with self._lock:  # a None usage means that model was unavailable (_outcome)
            for label, used in ((self.primary_label, p_usage), (self.second_label, s_usage)):
                self.unavailable_streak[label] = 0 if used is not None else self.unavailable_streak[label] + 1
        usages = [u for u in (p_usage, s_usage) if u is not None]
        if not usages:
            raise LLMUnavailable("both research models are unavailable")
        usage = combine_usages(*usages)
        if p_draft is None and s_draft is None:
            return None, usage
        if s_draft is None:
            return _reviewed(p_draft, SECOND_NO_ANSWER), usage
        if p_draft is None:
            # Every allergen here is flagged by the second model alone, so none may be "contains".
            flagged = list(dict.fromkeys([*s_draft.allergens_definite, *s_draft.allergens_possible]))
            only_second = s_draft.model_copy(update={"allergens_definite": [], "allergens_possible": flagged})
            return _reviewed(only_second, PRIMARY_NO_ANSWER), usage
        return self.merge(p_draft, s_draft), usage

    def merge(self, primary: IngredientDraft, second: IngredientDraft) -> ReviewedDraft:
        definite = list(primary.allergens_definite)
        possible = [
            k
            for k in dict.fromkeys(
                [*primary.allergens_possible, *second.allergens_definite, *second.allergens_possible]
            )
            if k not in definite
        ]
        notes = self.disagreements(primary, second)
        data = primary.model_dump()
        data.update(allergens_definite=definite, allergens_possible=possible)
        return ReviewedDraft(**data, review_note=_truncate("; ".join(notes)) if notes else None)

    def disagreements(self, primary: IngredientDraft, second: IngredientDraft) -> list[str]:
        p, s = self.primary_label, self.second_label
        notes = []
        if primary.step != second.step:
            notes.append(f"step: {p} {primary.step} / {s} {second.step}")
        p_role = role_for_function(primary.primary_function, self.rules)
        s_role = role_for_function(second.primary_function, self.rules)
        if p_role != s_role:
            notes.append(
                f"role: {p} {p_role} ({primary.primary_function}) / {s} {s_role} ({second.primary_function})"
            )
        if primary.source_unclear != second.source_unclear:
            notes.append(
                f"source unclear: {p} {_yes_no(primary.source_unclear)} / {s} {_yes_no(second.source_unclear)}"
            )
        p_flags, s_flags = _flagged(primary), _flagged(second)
        if p_flags != s_flags:
            parts = []
            if extra := sorted(s_flags - p_flags):
                parts.append(f"{s} also flags {', '.join(extra)}")
            if extra := sorted(p_flags - s_flags):
                parts.append(f"{p} also flags {', '.join(extra)}")
            notes.append("allergens: " + ", ".join(parts))
        return notes

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        return self.primary.same_ingredient(a, b)


def _outcome(future: Any) -> tuple[IngredientDraft | None, Usage | None]:
    """(draft, usage) from one model; (None, None) when it was unavailable. Other errors propagate."""
    try:
        return future.result()
    except LLMUnavailable:
        return None, None


def _reviewed(draft: IngredientDraft, note: str) -> ReviewedDraft:
    return ReviewedDraft(**draft.model_dump(), review_note=note)


def production_research_llm(
    settings: Settings, timeout: float | None = None, max_retries: int | None = None
) -> Any:
    """The site's research client (Settings.research_model), checked per Settings.research_checks."""
    llm = make_research_llm(settings, settings.research_model, timeout=timeout, max_retries=max_retries)
    if settings.research_checks == "off":
        return llm
    return CheckedResearchLLM(llm, settings, mode=settings.research_checks)


def _feedback(draft: IngredientDraft | None, failed: dict[str, str]) -> str:
    """The retry's message: the previous answer and every failed check, in the model's own terms."""
    previous = draft.model_dump_json() if draft is not None else "(no usable answer)"
    problems = "\n".join(f"- {msg}" for msg in failed.values())
    return (
        "Your previous answer for this ingredient broke these rules:\n"
        f"{problems}\n"
        f"Previous answer: {previous}\n"
        "Research the ingredient again and return a complete answer that follows every rule."
    )


def _summary(failed: dict[str, str]) -> str:
    return "; ".join(f"{name} ({msg})" for name, msg in failed.items())


class CheckedResearchLLM:
    """IngredientLLM that checks each draft in code (checks.py) and, in "retry" mode, retries once.

    The paired comparison: the first draft is what the plain agent would have stored, the final
    draft is what the eval-feedback agent stores, and both go on the trace. A passing first draft
    is published as is (one call). A failing one gets one retry carrying the failures; the retry is
    published if it passes, else the best draft goes on the review list with the failed checks as
    its note. A retry that is unavailable keeps the first draft, for review. "shadow" mode checks
    and traces only. Checks never change or remove an allergen.
    """

    def __init__(self, inner: Any, settings: Settings, mode: str = "shadow") -> None:
        self.inner = inner
        self.settings = settings
        self.mode = mode
        self.model_id = getattr(inner, "model_id", None) or getattr(inner, "model", None) or "unknown"
        system = getattr(inner, "system", "") or ""
        self.prompt_version = hashlib.sha256(system.encode()).hexdigest()[:12]

    @tracing.traced(
        "checked research",
        inputs=lambda self, name: {"name": name, "model": self.model_id, "mode": self.mode, "experiment": EXPERIMENT},
        outputs=lambda result: {},
    )
    def research(self, name: str) -> tuple[IngredientDraft | None, Usage]:
        started = time.monotonic()
        first, first_usage = self.inner.research(name)  # unavailable here propagates, as before
        results = run_checks(name, first)
        failed = failures(results)
        final, usages, attempts = first, [first_usage], 1
        retry_failed: dict[str, str] | None = None
        note: str | None = None
        if failed and self.mode == "retry":
            attempts = 2
            try:
                second, second_usage = self.inner.research(name, feedback=_feedback(first, failed))
            except LLMUnavailable:
                second = None
                note = f"checks failed; the retry was unavailable: {_summary(failed)}"
            else:
                usages.append(second_usage)
                retry_failed = failures(run_checks(name, second))
                if second is not None and not retry_failed:
                    final = second
                elif second is not None:
                    final = second
                    note = f"checks failed after a retry: {_summary(retry_failed)}"
                elif first is not None:
                    note = f"checks failed; the retry gave no answer: {_summary(failed)}"
            if final is not None and note:
                final = ReviewedDraft(**final.model_dump(), review_note=_truncate(note))
        usage = combine_usages(*usages)
        self._trace(first, final, results, failed, retry_failed, attempts, usage, started)
        return final, usage

    def _trace(
        self,
        first: IngredientDraft | None,
        final: IngredientDraft | None,
        results: dict[str, str | None],
        failed: dict[str, str],
        retry_failed: dict[str, str] | None,
        attempts: int,
        usage: Usage,
        started: float,
    ) -> None:
        def plain(d: IngredientDraft | None) -> dict[str, Any] | None:
            if d is None:
                return None
            data = d.model_dump()
            data.pop("review_note", None)
            return data

        try:
            cost = cost_of(usage, self.settings)
        except Exception:  # an unpriced model must not break research; the budget records it anyway
            cost = None
        tracing.record(
            experiment=EXPERIMENT,
            checks_version=CHECKS_VERSION,
            mode=self.mode,
            model=self.model_id,
            prompt_version=self.prompt_version,
            reasoning_effort="medium",
            checks={k: v or "pass" for k, v in results.items()},
            failed_checks=list(failed),
            attempts=attempts,
            retry_failed_checks=list(retry_failed) if retry_failed is not None else None,
            fixed_by_retry=attempts == 2 and retry_failed == {},
            answers_differ=plain(first) != plain(final),
            first_draft=plain(first),
            final=plain(final),
            outcome="no_answer" if final is None else ("review" if getattr(final, "review_note", None) else "published"),
            cost_usd=cost,
            latency_ms=round((time.monotonic() - started) * 1000),
        )

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        return self.inner.same_ingredient(a, b)
