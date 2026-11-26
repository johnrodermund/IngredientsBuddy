"""Research-model benchmark: Claude vs OpenAI researchers, plus TypeSafe JEV on decisions.

Two answer keys: the small confirmed YAML key (benchmark/ingredients.yaml), or the gold set
(benchmark/gold/gold.jsonl), which also scores definite against possible allergens and the
Haiku+Luna merge. Two arms: v1 is the old prompt and schema (IngredientDraftV1, kept here and
nowhere else), v2 the production ones.

Read-only with respect to the site: nothing here touches the knowledge base or ai_spend.
Everything (the planned calls, the answers, the metrics) lives in the results dict, which is
written to results.json and rendered to report.html in the caller's --out directory.
"""

import json
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal, Protocol

import httpx
import yaml
from jinja2 import Environment

from pydantic import BaseModel, Field, field_validator

from ingredientsbuddy.allergens import ALLERGENS, research_hits
from ingredientsbuddy.budget import cost_of
from ingredientsbuddy.config import Settings
from ingredientsbuddy.jev import JevClient, decide
from ingredientsbuddy.llm import (
    SHORT_LABEL_MAX_WORDS,
    IngredientDraft,
    LLMUnavailable,
    Reference,
    Usage,
    research_prompt,
)
from ingredientsbuddy.references import cfr_references, verify_references
from ingredientsbuddy.scoring.engine import load_rules, role_for_function

EFFORT = "medium"
MODEL_NAMES = ("haiku", "sonnet", "luna", "sol", "jev")
RESEARCHERS = ("haiku", "sonnet", "luna", "sol")
STRONG = ("sonnet", "sol")  # their consensus is the step reference where the key gives none
ALLERGEN_KEYS = [a.key for a in ALLERGENS]
ARMS = ("v1", "v2")
PROMPT_FILES = {"v1": "research_system_v1.md", "v2": "research_system.md"}
PUBLISH_EVERY_RUNS = 25  # results are also written after this many completed research runs
MERGE_PAIR = ("haiku", "luna")  # the two cheap models whose answers are merged field by field

# Rough planning numbers for --dry-run only (real runs report real usage).
CHARS_PER_TOKEN = 4
ASSUMED_RESEARCH_OUTPUT_TOKENS = 1500  # the draft plus medium-effort thinking
ASSUMED_ALIAS_TOKENS = (150, 30)
ASSUMED_JEV_OPINION_INPUT_TOKENS = 1800  # 14 questions over a short state
ASSUMED_JEV_SAME_INPUT_TOKENS = 150


class IngredientDraftV1(BaseModel):
    """The pre-Task-18 draft schema, kept only for the benchmark's v1 arm (optional fields, free
    allergen words, a model-chosen role and model-written URLs)."""

    canonical_name: str
    short_label: str
    aliases: list[str] = Field(default_factory=list)
    step: int = Field(ge=1, le=5)
    step_reason: str
    default_role: Literal["functional", "cosmetic"]
    source_materials: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    source_unclear: bool = False
    description: str
    references: list[Reference] = Field(default_factory=list)

    @field_validator("short_label")
    @classmethod
    def _cap_short_label(cls, value: str) -> str:
        return " ".join(value.split()[:SHORT_LABEL_MAX_WORDS])


DRAFT_TYPES: dict[str, type[BaseModel]] = {"v1": IngredientDraftV1, "v2": IngredientDraft}


class Researcher(Protocol):
    # May also offer research_raw(name) -> (draft, usage, raw text); the raw text is then logged.
    def research(self, name: str) -> tuple[BaseModel | None, Usage]: ...


class AliasChecker(Protocol):
    def same_ingredient_or_none(self, a: str, b: str) -> tuple[bool | None, Usage]: ...


@dataclass(frozen=True)
class Expected:
    name: str
    group: str
    expected_allergens: frozenset[str]
    expected_step: int | None = None
    expected_role: str | None = None
    expected_source_unclear: bool | None = None


@dataclass(frozen=True)
class AliasPair:
    a: str
    b: str
    same: bool


@dataclass
class Checkers:
    """What a run may call. Anything left None is skipped."""

    researchers: Mapping[str, Researcher] = field(default_factory=dict)
    jev: JevClient | None = None
    alias_haiku: AliasChecker | None = None


# ---------------------------------------------------------------- answer keys


def _load(path: Path) -> dict:
    data = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping with 'confirmed' and a list")
    return data


def load_ingredients(path: Path) -> tuple[bool, list[Expected]]:
    data = _load(path)
    out = []
    for row in data["ingredients"]:
        allergens = frozenset(row.get("expected_allergens") or [])
        if unknown := allergens - set(ALLERGEN_KEYS):
            raise ValueError(f"{path}: {row['name']!r} has unknown allergen keys {sorted(unknown)}")
        out.append(
            Expected(
                name=row["name"],
                group=row["group"],
                expected_allergens=allergens,
                expected_step=row.get("expected_step"),
                expected_role=row.get("expected_role"),
                expected_source_unclear=row.get("expected_source_unclear"),
            )
        )
    return bool(data.get("confirmed") is True), out


def load_alias_pairs(path: Path) -> tuple[bool, list[AliasPair]]:
    data = _load(path)
    return bool(data.get("confirmed") is True), [
        AliasPair(r["a"], r["b"], bool(r["same"])) for r in data["pairs"]
    ]


@dataclass(frozen=True)
class GoldRecord:
    name: str
    group: str
    required: frozenset[str]
    optional: frozenset[str]
    step: int
    acceptable_steps: tuple[int, ...]
    role: str
    source_unclear: bool


def load_prompt_examples(path: Path) -> set[str]:
    """Names used as worked examples in the v2 prompt: never scored (one per line, # comments)."""
    lines = (line.strip() for line in path.read_text("utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def load_gold(path: Path, exclude: set[str]) -> tuple[list[GoldRecord], list[str]]:
    """(gold records to score, names skipped because they are prompt examples)."""
    records, skipped = [], []
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["name"] in exclude:
            skipped.append(row["name"])
            continue
        g = row["gold"]
        required, optional = frozenset(g["required_allergens"]), frozenset(g["optional_allergens"])
        if unknown := (required | optional) - set(ALLERGEN_KEYS):
            raise ValueError(f"{path}: {row['name']!r} has unknown allergen keys {sorted(unknown)}")
        records.append(
            GoldRecord(
                name=row["name"],
                group=row["group"],
                required=required,
                optional=optional,
                step=int(g["step"]),
                acceptable_steps=tuple(int(s) for s in g["acceptable_steps"]),
                role=g["role"],
                source_unclear=bool(g["source_unclear"]),
            )
        )
    return records, skipped


def expected_from_gold(gold: list[GoldRecord]) -> list[Expected]:
    """The plain answer key the per-model metrics use (required allergens must be flagged)."""
    return [
        Expected(g.name, g.group, g.required, g.step, g.role, g.source_unclear) for g in gold
    ]


# ---------------------------------------------------------------- scoring helpers


def _as_dict(draft: BaseModel | dict) -> dict:
    return draft.model_dump() if isinstance(draft, BaseModel) else draft


def is_v2(draft: dict) -> bool:
    return "allergens_definite" in draft


_RULES = load_rules()


def draft_role(draft: BaseModel | dict) -> str:
    """The role a draft gives: v1 names it, v2's is derived from primary_function by rules.yaml."""
    d = _as_dict(draft)
    return role_for_function(d["primary_function"], _RULES) if is_v2(d) else d["default_role"]


def draft_states(draft: BaseModel | dict) -> dict[str, str]:
    """The allergen keys a shopper would see for this draft alone: "contains" or "may_contain".

    The same rules as production (allergens.research_hits). A v1 draft is read with the v1 rule:
    its declared allergens were downgraded to "may contain" when the source was unclear.
    """
    d = _as_dict(draft)
    unclear = d["source_unclear"]
    if is_v2(d):
        definite, possible = d["allergens_definite"], d["allergens_possible"]
    else:
        definite, possible = ([], d["allergens"]) if unclear else (d["allergens"], [])
    contains, may = research_hits("", d["source_materials"], definite, possible, unclear)
    return {k: "contains" if contains[k] else "may_contain" for k in ALLERGEN_KEYS if contains[k] or may[k]}


def flagged_allergens(draft: BaseModel | dict) -> set[str]:
    """Allergen keys a draft flags at all, as production does (declared allergens and source words)."""
    return set(draft_states(draft))


def _consensus(values: list[Any]) -> Any:
    """The single most common value, or None for no values or a tie at the top."""
    top = Counter(values).most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None
    return top[0][0]


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


# ---------------------------------------------------------------- running


def model_ids(settings: Settings) -> dict[str, str]:
    """The model id each benchmark name asks for."""
    return {
        "haiku": settings.haiku_model_id,
        "sonnet": settings.sonnet_model_id,
        "luna": settings.openai_cheap_model_id,
        "sol": settings.openai_strong_model_id,
        "jev": settings.jev_model_id,
    }


def _serves(requested: str, served: str | None) -> bool:
    """True when the answering model is the one asked for (a dated snapshot of it counts); unknown is fine."""
    return served is None or served == requested or served.startswith(requested + "-")


def _failure_text(e: Exception) -> str:
    if isinstance(e, LLMUnavailable):
        return f"unavailable: {e}"
    return f"{type(e).__name__}: {e}"


def _tokens(usage: Usage) -> dict[str, int]:
    return {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read": usage.cache_read_tokens,
        "cache_creation": usage.cache_creation_tokens,
    }


def _research_one(
    model: str, researcher: Researcher, name: str, repeat: int, settings: Settings, http: httpx.Client | None
) -> dict:
    """One research call. `http` None skips the reference check (--no-references): no network."""
    start = time.perf_counter()
    draft: BaseModel | None = None
    failure: str | None = None
    cost = 0.0
    served: str | None = None
    raw: str | None = None
    tokens: dict[str, int] | None = None
    try:
        research_raw = getattr(researcher, "research_raw", None)
        if research_raw is not None:
            draft, usage, raw = research_raw(name)
        else:
            draft, usage = researcher.research(name)
        cost = cost_of(usage, settings)
        served = usage.served_model
        tokens = _tokens(usage)
        if draft is None:
            failure = "no usable draft (refusal, truncation or schema failure)"
    except Exception as e:  # one bad call must never lose the paid results of the others
        failure = _failure_text(e)
    seconds = time.perf_counter() - start
    kept: list[dict] | None = None
    proposed = 0
    reference_error = None
    if draft is not None:
        if isinstance(draft, IngredientDraft):  # v2: section numbers, the links are built in code
            proposed, refs = len(draft.cfr_sections), cfr_references(draft.cfr_sections)
        else:
            proposed, refs = len(draft.references), draft.references
        if http is not None:
            try:
                kept = [r.model_dump() for r in verify_references(refs, http)]
            except Exception as e:
                kept, reference_error = [], _failure_text(e)
    return {
        "model": model,
        "name": name,
        "repeat": repeat,
        "draft": draft.model_dump() if draft else None,
        "raw": raw,
        "tokens": tokens,
        "failure": failure,
        "cost_usd": cost,
        "seconds": seconds,
        "served_model": served,
        "references_proposed": proposed,
        "references_kept": kept,
        "reference_error": reference_error,
    }


def _run_model(
    model, researcher, names, repeats, settings, http, runs: list, stop: threading.Event,
    on_run: Callable[[], None] = lambda: None,
) -> None:
    """Appends each finished run to `runs` as it completes, so an interrupt keeps what was paid for."""
    for name in names:
        for r in range(1, repeats + 1):
            if stop.is_set():
                return
            runs.append(_research_one(model, researcher, name, r, settings, http))
            on_run()


def _run_jev(jev: JevClient, names: list[str], settings: Settings) -> dict:
    rows: dict[str, dict] = {}
    pinned = None
    for name in names:
        try:
            op = jev.opinion(name)
        except Exception as e:
            rows[name] = {"failure": _failure_text(e)}
            continue
        pinned = op.model
        rows[name] = {
            "probabilities": op.allergens,
            "decisions": {k: decide(p, settings) for k, p in op.allergens.items()},
            "step": op.step,
            "role": op.role,
            "cost_usd": cost_of(op.usage, settings),
        }
    return {"model": pinned or settings.jev_model_id, "names": rows}


def _run_alias(pairs: list[AliasPair], checkers: Checkers, settings: Settings) -> list[dict]:
    rows = []
    for pair in pairs:
        row: dict[str, Any] = {"a": pair.a, "b": pair.b, "same": pair.same, "jev": None, "haiku": None}
        if checkers.jev:
            try:
                got = checkers.jev.same(pair.a, pair.b)
                row["jev"] = {"p": got.p, "decision": decide(got.p, settings), "cost_usd": cost_of(got.usage, settings)}
            except Exception as e:
                row["jev"] = {"failure": _failure_text(e)}
        if checkers.alias_haiku:
            try:
                same, usage = checkers.alias_haiku.same_ingredient_or_none(pair.a, pair.b)
                cost = cost_of(usage, settings)
                if same is None:  # a refusal or unusable answer is a failure, never "different"
                    row["haiku"] = {"failure": "no usable answer (refusal or bad output)", "cost_usd": cost}
                else:
                    row["haiku"] = {"same": same, "cost_usd": cost}
            except Exception as e:
                row["haiku"] = {"failure": _failure_text(e)}
        rows.append(row)
    return rows


def _gold_json(g: GoldRecord) -> dict:
    return {
        "required": sorted(g.required),
        "optional": sorted(g.optional),
        "step": g.step,
        "acceptable_steps": list(g.acceptable_steps),
        "role": g.role,
        "source_unclear": g.source_unclear,
    }


def run_benchmark(
    expected: list[Expected],
    pairs: list[AliasPair],
    checkers: Checkers,
    repeats: int,
    settings: Settings,
    http: httpx.Client,
    on_update: Callable[[dict], None] | None = None,
    arm: str = "v2",
    references: bool = True,
    gold: list[GoldRecord] | None = None,
    excluded: Sequence[str] = (),
) -> dict:
    """Run everything the checkers cover. Models run side by side (one thread each), each in order.

    `on_update(results)` is called after every model and phase and once more on the way out
    (including on KeyboardInterrupt), so whatever was paid for is always written by the caller.
    `arm` is recorded (the checkers already carry its prompt and schema); `references=False`
    skips the network check; `gold` adds the gold-set metrics; `excluded` names the prompt
    examples left out of scoring.
    """
    names = [e.name for e in expected]
    order = {m: i for i, m in enumerate(checkers.researchers)}
    live_runs: list[dict] = []  # appended to by the model threads
    results: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repeats": repeats,
        "effort": EFFORT,
        "arm": arm,
        "prompt": PROMPT_FILES[arm],
        "references_checked": references,
        "excluded_names": list(excluded),
        "gold": {g.name: _gold_json(g) for g in gold} if gold else None,
        "models": list(checkers.researchers),
        "model_ids": {m: model_ids(settings)[m] for m in checkers.researchers},
        "expected": [
            {
                "name": e.name,
                "group": e.group,
                "expected_allergens": sorted(e.expected_allergens),
                "expected_step": e.expected_step,
                "expected_role": e.expected_role,
                "expected_source_unclear": e.expected_source_unclear,
            }
            for e in expected
        ],
        "runs": [],
        "jev": None,
        "alias": [],
    }

    lock = threading.Lock()  # model threads publish too (every PUBLISH_EVERY_RUNS runs)

    def publish() -> None:
        with lock:
            results["runs"] = sorted(
                list(live_runs), key=lambda r: (order[r["model"]], names.index(r["name"]), r["repeat"])
            )
            results["metrics"] = compute_metrics(results)
            if on_update:
                on_update(results)

    def on_run() -> None:
        if len(live_runs) % PUBLISH_EVERY_RUNS == 0:
            publish()

    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=max(1, len(checkers.researchers)))
    try:
        futures = [
            pool.submit(
                _run_model, m, r, names, repeats, settings, http if references else None, live_runs, stop, on_run
            )
            for m, r in checkers.researchers.items()
        ]
        for f in as_completed(futures):
            f.result()
            publish()
        if checkers.jev:
            results["jev"] = _run_jev(checkers.jev, names, settings)
            publish()
        if checkers.jev or checkers.alias_haiku:
            results["alias"] = _run_alias(pairs, checkers, settings)
            publish()
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        publish()
    return results


# ---------------------------------------------------------------- metrics


def _references(results: dict, exclude_model: str | None = None) -> dict[str, dict]:
    """Per name, the reference step, role and source-unclear flag: the key where given, else the
    strong-tier consensus. `exclude_model` leaves that model's own runs out (leave-one-out), so a
    strong model is never scored against itself."""
    ok_strong = [
        r for r in results["runs"] if r["model"] in STRONG and r["model"] != exclude_model and r["draft"]
    ]
    refs = {}
    for e in results["expected"]:
        mine = [r["draft"] for r in ok_strong if r["name"] == e["name"]]
        refs[e["name"]] = {
            "step": e["expected_step"] or _consensus([d["step"] for d in mine]),
            "role": e["expected_role"] or _consensus([draft_role(d) for d in mine]),
            "unclear": e["expected_source_unclear"]
            if e["expected_source_unclear"] is not None
            else _consensus([d["source_unclear"] for d in mine]),
        }
    return refs


def _agreement(pairs: list[tuple[Any, Any]]) -> dict:
    scored = [(got, ref) for got, ref in pairs if ref is not None]
    return {"scored": len(scored), "exact": sum(g == r for g, r in scored)}


def _step_agreement(pairs: list[tuple[int, int | None]]) -> dict:
    out = _agreement(pairs)
    scored = [(g, r) for g, r in pairs if r is not None]
    out["within_one"] = sum(abs(g - r) <= 1 for g, r in scored)
    out["exact_rate"] = _rate(out["exact"], out["scored"])
    out["within_one_rate"] = _rate(out["within_one"], out["scored"])
    return out


def _flat_agreement(pairs: list[tuple[Any, Any]]) -> dict:
    out = _agreement(pairs)
    out["rate"] = _rate(out["exact"], out["scored"])
    return out


def _researcher_metrics(model: str, results: dict, refs: dict, key: dict) -> dict:
    runs = [r for r in results["runs"] if r["model"] == model]
    ok = [r for r in runs if r["draft"]]
    misses, overclaims = [], []
    for r in ok:
        flagged = flagged_allergens(r["draft"])
        want = set(key[r["name"]]["expected_allergens"])
        if want - flagged:
            misses.append({"name": r["name"], "repeat": r["repeat"], "allergens": sorted(want - flagged)})
        if flagged - want:
            overclaims.append({"name": r["name"], "repeat": r["repeat"], "allergens": sorted(flagged - want)})
    by_name: dict[str, list[dict]] = {}
    for r in runs:
        by_name.setdefault(r["name"], []).append(r)
    consistent = comparable = 0
    for rs in by_name.values():
        if len(rs) < 2:
            continue
        comparable += 1
        if any(r["draft"] is None for r in rs):  # a failed run is never "consistent"
            continue
        steps = {r["draft"]["step"] for r in rs}
        sets = {frozenset(flagged_allergens(r["draft"])) for r in rs}
        consistent += len(steps) == 1 and len(sets) == 1
    asked = results.get("model_ids", {}).get(model)
    mismatches = [
        {"name": r["name"], "repeat": r["repeat"], "served": r["served_model"]}
        for r in runs
        if asked and not _serves(asked, r.get("served_model"))
    ]
    return {
        "runs": len(runs),
        "failures": len(runs) - len(ok),
        "schema_failure_rate": _rate(len(runs) - len(ok), len(runs)),
        "failed": [{"name": r["name"], "repeat": r["repeat"], "failure": r["failure"]} for r in runs if not r["draft"]],
        "served_mismatches": mismatches,
        "allergen_misses": misses,
        "allergen_overclaims": overclaims,
        "disqualified": bool(misses),
        "step": _step_agreement([(r["draft"]["step"], refs[r["name"]]["step"]) for r in ok]),
        "role": _flat_agreement([(draft_role(r["draft"]), refs[r["name"]]["role"]) for r in ok]),
        "source_unclear": _flat_agreement(
            [(r["draft"]["source_unclear"], refs[r["name"]]["unclear"]) for r in ok]
        ),
        "consistency": {"names": comparable, "consistent": consistent, "rate": _rate(consistent, comparable)},
        "mean_cost_usd": mean(r["cost_usd"] for r in runs) if runs else None,
        "total_cost_usd": sum(r["cost_usd"] for r in runs),
        "mean_seconds": mean(r["seconds"] for r in runs) if runs else None,
    }


def _jev_metrics(results: dict, refs: dict, key: dict) -> dict | None:
    jev = results["jev"]
    if jev is None:
        return None
    rows = {n: r for n, r in jev["names"].items() if "decisions" in r}
    misses, overclaims, unsure, unsure_expected, total = [], [], 0, [], 0
    for name, row in rows.items():
        want = set(key[name]["expected_allergens"])
        for k, dec in row["decisions"].items():
            total += 1
            unsure += dec == "unsure"
            if k in want and dec == "no":
                misses.append({"name": name, "allergen": k})
            if k in want and dec == "unsure":
                unsure_expected.append({"name": name, "allergen": k})
            if k not in want and dec == "yes":
                overclaims.append({"name": name, "allergen": k})
    return {
        "model": jev["model"],
        "names": len(rows),
        "failures": len(jev["names"]) - len(rows),
        "allergen_misses": misses,
        "allergen_overclaims": overclaims,
        "unsure_rate": _rate(unsure, total),
        "unsure_on_expected": unsure_expected,
        "disqualified": bool(misses),
        "step": _step_agreement([(r["step"], refs[n]["step"]) for n, r in rows.items()]),
        "role": _flat_agreement([(r["role"], refs[n]["role"]) for n, r in rows.items()]),
        "total_cost_usd": sum(r["cost_usd"] for r in rows.values()),
    }


def _alias_metrics(rows: list[dict], who: str) -> dict | None:
    answered = [r for r in rows if r[who] and "failure" not in r[who]]
    if not rows or not any(r[who] for r in rows):
        return None

    def said_same(r: dict) -> bool | None:
        if who == "haiku":
            return r["haiku"]["same"]
        return {"yes": True, "no": False}.get(r["jev"]["decision"])

    decided = [(r, said_same(r)) for r in answered]
    return {
        "pairs": len(rows),
        "errors": len(rows) - len(answered),
        "correct": sum(s is not None and s == r["same"] for r, s in decided),
        "accuracy": _rate(sum(s is not None and s == r["same"] for r, s in decided), len(rows)),
        "false_merges": [f"{r['a']} / {r['b']}" for r, s in decided if s is True and not r["same"]],
        "false_splits": [f"{r['a']} / {r['b']}" for r, s in decided if s is False and r["same"]],
        "unsure": sum(s is None for _, s in decided),
        "unsure_rate": _rate(sum(s is None for _, s in decided), len(rows)),
        "total_cost_usd": sum(r[who].get("cost_usd", 0.0) for r in rows if r[who]),
    }


# ---------------------------------------------------------------- gold-set metrics


def _gold_score(g: dict, step: int, role: str, unclear: bool, states: dict[str, str]) -> dict:
    """One answer against one gold record. "contains" is right only for a required allergen of an
    ingredient whose source gold calls clear; everything else flagged should be "may contain"."""
    required, optional = set(g["required"]), set(g["optional"])
    expect_contains = set() if g["source_unclear"] else required
    misses = sorted(required - set(states))
    wrong_contains = sorted(k for k, s in states.items() if s == "contains" and k not in expect_contains)
    wrong_downgrades = sorted(k for k in expect_contains if states.get(k) == "may_contain")
    step_ok, role_ok, unclear_ok = step in g["acceptable_steps"], role == g["role"], unclear == g["source_unclear"]
    return {
        "misses": misses,
        "wrong_contains": wrong_contains,
        "wrong_downgrades": wrong_downgrades,
        "overclaims": sorted(set(states) - required - optional),
        "step_exact": step == g["step"],
        "step_ok": step_ok,
        "role_ok": role_ok,
        "unclear_ok": unclear_ok,
        "fully_right": step_ok and role_ok and unclear_ok,
    }


def _gold_summary(scored: list[tuple[str, int, dict]]) -> dict:
    """Totals over (name, repeat, score) triples."""

    def listed(field: str) -> list[dict]:
        return [{"name": n, "repeat": r, "allergens": s[field]} for n, r, s in scored if s[field]]

    def count(field: str) -> int:
        return sum(bool(s[field]) for _, _, s in scored)

    misses = listed("misses")
    wrong_contains, wrong_downgrades = listed("wrong_contains"), listed("wrong_downgrades")
    return {
        "scored": len(scored),
        "allergen_misses": misses,
        "disqualified": bool(misses),
        "wrong_contains": wrong_contains,
        "wrong_downgrades": wrong_downgrades,
        "overclaims": listed("overclaims"),
        "definite_possible_correct": sum(
            not (s["misses"] or s["wrong_contains"] or s["wrong_downgrades"]) for _, _, s in scored
        ),
        "step": {"exact": count("step_exact"), "acceptable": count("step_ok")},
        "role": {"correct": count("role_ok")},
        "source_unclear": {"correct": count("unclear_ok")},
        "fully_right": count("fully_right"),
    }


def _gold_model_metrics(model: str, results: dict) -> dict:
    gold = results["gold"]
    scored = [
        (r["name"], r["repeat"], _gold_score(
            gold[r["name"]], r["draft"]["step"], draft_role(r["draft"]), r["draft"]["source_unclear"],
            draft_states(r["draft"]),
        ))
        for r in results["runs"]
        if r["model"] == model and r["draft"] and r["name"] in gold
    ]
    return _gold_summary(scored)


def merge_drafts(a: dict, b: dict) -> dict:
    """The review's field-by-field merge of two answers (section 5)."""
    sa, sb = draft_states(a), draft_states(b)
    ra, rb = draft_role(a), draft_role(b)
    allergens = {
        k: "contains" if sa.get(k) == sb.get(k) == "contains" else "may_contain"
        for k in ALLERGEN_KEYS
        if k in sa or k in sb
    }  # definite only when both say so: the merge can only add flags
    disagree = [
        field
        for field, same in (
            ("step", a["step"] == b["step"]),
            ("role", ra == rb),
            ("source_unclear", a["source_unclear"] == b["source_unclear"]),
            ("allergens", sa == sb),
        )
        if not same
    ]
    return {
        "step": max(a["step"], b["step"]),
        "role": ra if ra == rb else "cosmetic",
        "source_unclear": a["source_unclear"] and b["source_unclear"],
        "allergens": allergens,
        "disagree": disagree,
    }


def _merge_metrics(results: dict) -> dict:
    gold = results["gold"]
    first, second = MERGE_PAIR
    by_key = {(r["model"], r["name"], r["repeat"]): r for r in results["runs"] if r["draft"]}
    agreement = {"step": 0, "role": 0, "source_unclear": 0, "allergens": 0}
    merged, queued, scored, residual = [], [], [], 0
    for e in results["expected"]:
        for repeat in range(1, results["repeats"] + 1):
            a, b = by_key.get((first, e["name"], repeat)), by_key.get((second, e["name"], repeat))
            if a is None or b is None or e["name"] not in gold:
                continue
            m = merge_drafts(a["draft"], b["draft"])
            for field in agreement:
                agreement[field] += field not in m["disagree"]
            score = _gold_score(gold[e["name"]], m["step"], m["role"], m["source_unclear"], m["allergens"])
            is_queued = bool(m["disagree"])
            if is_queued:
                if {"name": e["name"], "repeat": repeat} not in queued:
                    queued.append({"name": e["name"], "repeat": repeat})
            elif not score["fully_right"] or any(
                score[k] for k in ("misses", "wrong_contains", "wrong_downgrades")
            ):
                residual += 1
            scored.append((e["name"], repeat, score))
            merged.append({"name": e["name"], "repeat": repeat, "queued": is_queued, **m})
    return {
        "models": list(MERGE_PAIR),
        "pairs": len(merged),
        "agreement": agreement,
        "queued": queued,
        "queue_size": len({q["name"] for q in queued}),  # names the owner would review
        "merged": merged,
        "scores": {**_gold_summary(scored), "residual_errors": residual},
    }


def gold_metrics(results: dict) -> dict:
    models = {m: _gold_model_metrics(m, results) for m in results["models"]}
    merge = _merge_metrics(results) if set(MERGE_PAIR) <= set(results["models"]) else None
    return {"models": models, "merge": merge}


def compute_metrics(results: dict) -> dict:
    key = {e["name"]: e for e in results["expected"]}
    refs = _references(results)
    return {
        "models": {
            m: _researcher_metrics(m, results, _references(results, exclude_model=m), key)
            for m in results["models"]
        },
        "jev": _jev_metrics(results, refs, key),
        "alias": {w: _alias_metrics(results["alias"], w) for w in ("jev", "haiku")},
        "gold": gold_metrics(results) if results.get("gold") else None,
    }


# ---------------------------------------------------------------- dry run


def plan(
    expected: list[Expected],
    pairs: list[AliasPair],
    models: list[str],
    repeats: int,
    settings: Settings,
    arm: str = "v2",
) -> tuple[list[str], float]:
    """Planned calls and a rough cost estimate. Calls nothing."""
    ids = model_ids(settings)
    per_call_in = len(research_prompt(PROMPT_FILES[arm])) // CHARS_PER_TOKEN + 40
    lines, total = [f"arm {arm} (prompt {PROMPT_FILES[arm]})"], 0.0

    def est(model_id: str, n: int, tin: int, tout: int) -> float:
        return cost_of(Usage(model_id, tin, tout), settings) * n

    for m in models:
        if m == "jev":
            n = len(expected)
            cost = est(ids["jev"], n, ASSUMED_JEV_OPINION_INPUT_TOKENS, 0)
            lines.append(f"jev: {n} opinion calls ({n} names x 14 questions), est ${cost:.4f}")
        else:
            n = len(expected) * repeats
            cost = est(ids[m], n, per_call_in, ASSUMED_RESEARCH_OUTPUT_TOKENS)
            lines.append(
                f"{m} ({ids[m]}, effort {EFFORT}): {n} research calls "
                f"({len(expected)} names x {repeats} repeats), est ${cost:.4f}"
            )
        total += cost
    if "jev" in models and pairs:
        cost = est(ids["jev"], len(pairs), ASSUMED_JEV_SAME_INPUT_TOKENS, 0)
        lines.append(f"jev: {len(pairs)} alias calls, est ${cost:.4f}")
        total += cost
    if "haiku" in models and pairs:
        cost = est(ids["haiku"], len(pairs), *ASSUMED_ALIAS_TOKENS)
        lines.append(f"haiku: {len(pairs)} alias calls, est ${cost:.4f}")
        total += cost
    lines.append(
        f"rough estimate (about {per_call_in} input and {ASSUMED_RESEARCH_OUTPUT_TOKENS} output tokens "
        f"per research call, no caching): ${total:.4f}"
    )
    return lines, total


# ---------------------------------------------------------------- output


def write_results(results: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path, html_path = out / "results.json", out / "report.html"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    html_path.write_text(render_report(results), encoding="utf-8")
    return json_path, html_path


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _usd(v: float | None) -> str:
    return "n/a" if v is None else f"${v:.4f}"


def _cells(results: dict) -> list[dict]:
    """Per name: the key, each model's draft(s) side by side, and JEV."""
    rows = []
    jev = (results["jev"] or {}).get("names", {})
    for e in results["expected"]:
        want = set(e["expected_allergens"])
        cells = {}
        for m in results["models"]:
            lines = []
            for r in (r for r in results["runs"] if r["model"] == m and r["name"] == e["name"]):
                d = r["draft"]
                if d is None:
                    lines.append({"text": f"#{r['repeat']} FAILED: {r['failure']}", "failed": True})
                    continue
                states = draft_states(d)
                flagged = set(states)
                contains = sorted(k for k, s in states.items() if s == "contains")
                may = sorted(k for k, s in states.items() if s == "may_contain")
                kept = r["references_kept"]
                lines.append(
                    {
                        "text": (
                            f"#{r['repeat']} step {d['step']}, {draft_role(d)}, "
                            f"{'source unclear, ' if d['source_unclear'] else ''}"
                            f"contains [{', '.join(contains)}], may [{', '.join(may)}], "
                            f"label \"{d['short_label']}\", "
                            f"refs {'not checked' if kept is None else len(kept)}/{r['references_proposed']}"
                        ),
                        "bad": bool(want - flagged),
                        "warn": bool(flagged - want),
                    }
                )
            cells[m] = lines
        j = jev.get(e["name"])
        jev_line = None
        if j and "decisions" in j:
            yes = sorted(k for k, v in j["decisions"].items() if v == "yes")
            maybe = sorted(k for k, v in j["decisions"].items() if v == "unsure")
            jev_line = {
                "text": f"step {j['step']}, {j['role']}, yes [{', '.join(yes)}], unsure [{', '.join(maybe)}]",
                "bad": any(k in want and v == "no" for k, v in j["decisions"].items()),
            }
        rows.append({"e": e, "cells": cells, "jev": jev_line})
    return rows


_TEMPLATE = Environment(autoescape=True).from_string("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Research-model benchmark</title>
<style>
body{font:14px/1.4 system-ui,sans-serif;margin:1.5rem;color:#222}
table{border-collapse:collapse;margin:.5rem 0 1.5rem}
th,td{border:1px solid #ccc;padding:.3rem .5rem;vertical-align:top;text-align:left}
th{background:#f3f3f3}.failed{background:#e4e4e4;color:#555;font-style:italic}.bad{background:#fdd}.warn{background:#ffefc2}.dq{color:#b00020;font-weight:600}
.small{font-size:12px}
</style></head><body>
<h1>Research-model benchmark</h1>
<p>Generated {{ r.generated_at }}. Arm {{ r.arm }} ({{ r.prompt }}). Effort {{ r.effort }}, {{ r.repeats }} repeat(s).
{% if not r.references_checked %}References not checked. {% endif %}Allergen misses disqualify a model.
Red cells miss an expected allergen; amber cells overclaim. The short labels are for you to judge; they are not scored.</p>

<h2>Researchers</h2>
<table><tr><th>Model</th><th>Allergen misses</th><th>Overclaims</th><th>Step exact</th><th>Step within 1</th>
<th>Role</th><th>Source unclear</th><th>Schema failures</th><th>Repeat consistency</th><th>Mean cost</th><th>Mean time</th></tr>
{% for m, x in r.metrics.models.items() %}<tr><td>{{ m }}</td>
<td class="{{ 'dq' if x.disqualified }}">{{ x.allergen_misses|length }}{% if x.disqualified %} (disqualified){% endif %}</td>
<td>{{ x.allergen_overclaims|length }}</td>
<td>{{ pct(x.step.exact_rate) }} ({{ x.step.exact }}/{{ x.step.scored }})</td>
<td>{{ pct(x.step.within_one_rate) }} ({{ x.step.within_one }}/{{ x.step.scored }})</td>
<td>{{ pct(x.role.rate) }}</td><td>{{ pct(x.source_unclear.rate) }}</td>
<td>{{ pct(x.schema_failure_rate) }} ({{ x.failures }}/{{ x.runs }})</td>
<td>{{ pct(x.consistency.rate) }} ({{ x.consistency.consistent }}/{{ x.consistency.names }})</td>
<td>{{ usd(x.mean_cost_usd) }}</td><td>{{ '%.1f'|format(x.mean_seconds) if x.mean_seconds is not none else 'n/a' }} s</td></tr>
{% endfor %}</table>
{% for m, x in r.metrics.models.items() if x.allergen_misses %}<p class="small"><b>{{ m }} misses:</b>
{% for a in x.allergen_misses %}{{ a.name }} #{{ a.repeat }} ({{ a.allergens|join(', ') }}){{ '; ' if not loop.last }}{% endfor %}</p>{% endfor %}
{% for m, x in r.metrics.models.items() if x.failed %}<p class="small"><b>{{ m }} failed runs (not scored for allergens):</b>
{% for f in x.failed %}{{ f.name }} #{{ f.repeat }} ({{ f.failure }}){{ '; ' if not loop.last }}{% endfor %}</p>{% endfor %}
{% for m, x in r.metrics.models.items() if x.served_mismatches %}<p class="dq">MODEL MISMATCH: {{ m }} asked for {{ r.model_ids[m] }}
but {{ x.served_mismatches|length }} run(s) were served by {{ x.served_mismatches|map(attribute='served')|unique|join(', ') }}.
This model's numbers are not the model's own.</p>{% endfor %}

{% if r.metrics.gold %}{% set g = r.metrics.gold %}<h2>Gold set ({{ r.gold|length }} names scored{% if r.excluded_names %}, {{ r.excluded_names|length }} prompt example(s) excluded{% endif %})</h2>
<p class="small">"Contains" is right only for a required allergen of an ingredient gold calls source-clear; a wrong "contains" is
a definite claim gold does not support, a wrong downgrade shows "may contain" where gold says "contains".</p>
<table><tr><th>Model</th><th>Scored</th><th>Allergen misses</th><th>Wrong "contains"</th><th>Wrong downgrades</th><th>Overclaims</th>
<th>Definite/possible right</th><th>Step exact</th><th>Step acceptable</th><th>Role</th><th>Source unclear</th><th>Fully right</th></tr>
{% for m, x in g.models.items() %}<tr><td>{{ m }}</td><td>{{ x.scored }}</td>
<td class="{{ 'dq' if x.disqualified }}">{{ x.allergen_misses|length }}</td><td>{{ x.wrong_contains|length }}</td>
<td>{{ x.wrong_downgrades|length }}</td><td>{{ x.overclaims|length }}</td><td>{{ x.definite_possible_correct }}</td>
<td>{{ x.step.exact }}</td><td>{{ x.step.acceptable }}</td><td>{{ x.role.correct }}</td><td>{{ x.source_unclear.correct }}</td>
<td>{{ x.fully_right }}</td></tr>{% endfor %}
{% if g.merge %}{% set s = g.merge.scores %}<tr><td>merge ({{ g.merge.models|join(' + ') }})</td><td>{{ s.scored }}</td>
<td class="{{ 'dq' if s.disqualified }}">{{ s.allergen_misses|length }}</td><td>{{ s.wrong_contains|length }}</td>
<td>{{ s.wrong_downgrades|length }}</td><td>{{ s.overclaims|length }}</td><td>{{ s.definite_possible_correct }}</td>
<td>{{ s.step.exact }}</td><td>{{ s.step.acceptable }}</td><td>{{ s.role.correct }}</td><td>{{ s.source_unclear.correct }}</td>
<td>{{ s.fully_right }}</td></tr>{% endif %}</table>
{% for m, x in g.models.items() if x.allergen_misses %}<p class="dq small">{{ m }} misses:
{% for a in x.allergen_misses %}{{ a.name }} #{{ a.repeat }} ({{ a.allergens|join(', ') }}){{ '; ' if not loop.last }}{% endfor %}</p>{% endfor %}
{% if g.merge %}<p class="small">Merge: {{ g.merge.pairs }} pairs; agreement step {{ g.merge.agreement.step }}, role {{ g.merge.agreement.role }},
source unclear {{ g.merge.agreement.source_unclear }}, allergens {{ g.merge.agreement.allergens }}.
Queued for review (any disagreement): {{ g.merge.queue_size }} name(s); errors among the auto-accepted: {{ g.merge.scores.residual_errors }}.</p>{% endif %}
{% endif %}

{% if r.metrics.jev %}{% set j = r.metrics.jev %}<h2>JEV ({{ j.model }}) second opinion</h2>
<table><tr><th>Allergen misses</th><th>Overclaims</th><th>Unsure rate</th><th>Unsure on an expected allergen</th>
<th>Step exact</th><th>Step within 1</th><th>Role</th><th>Cost</th></tr>
<tr><td class="{{ 'dq' if j.disqualified }}">{{ j.allergen_misses|length }}</td><td>{{ j.allergen_overclaims|length }}</td>
<td>{{ pct(j.unsure_rate) }}</td><td>{{ j.unsure_on_expected|length }}</td>
<td>{{ pct(j.step.exact_rate) }}</td><td>{{ pct(j.step.within_one_rate) }}</td><td>{{ pct(j.role.rate) }}</td>
<td>{{ usd(j.total_cost_usd) }}</td></tr></table>{% endif %}

{% set aj = r.metrics.alias.jev %}{% set ah = r.metrics.alias.haiku %}{% if aj or ah %}<h2>Alias check</h2>
<table><tr><th>Checker</th><th>Accuracy</th><th>False merges (dangerous)</th><th>False splits</th><th>Unsure</th><th>Errors</th><th>Cost</th></tr>
{% for who, x in (('JEV', aj), ('Haiku', ah)) if x %}<tr><td>{{ who }}</td><td>{{ pct(x.accuracy) }} ({{ x.correct }}/{{ x.pairs }})</td>
<td class="{{ 'dq' if x.false_merges }}">{{ x.false_merges|length }}{% if x.false_merges %}: {{ x.false_merges|join('; ') }}{% endif %}</td>
<td>{{ x.false_splits|length }}{% if x.false_splits %}: {{ x.false_splits|join('; ') }}{% endif %}</td>
<td>{{ x.unsure }} ({{ pct(x.unsure_rate) }})</td><td>{{ x.errors }}</td><td>{{ usd(x.total_cost_usd) }}</td></tr>{% endfor %}</table>{% endif %}

<h2>Per name, side by side</h2>
<table><tr><th>Name</th><th>Expected</th>{% for m in r.models %}<th>{{ m }}</th>{% endfor %}{% if r.jev %}<th>jev</th>{% endif %}</tr>
{% for row in rows %}<tr><td>{{ row.e.name }}<br><span class="small">{{ row.e.group }}</span></td>
<td class="small">step {{ row.e.expected_step or '(consensus)' }}<br>allergens [{{ row.e.expected_allergens|join(', ') }}]</td>
{% for m in r.models %}<td class="small">{% for l in row.cells[m] %}<div class="{{ 'failed' if l.failed else ('bad' if l.bad else ('warn' if l.warn)) }}">{{ l.text }}</div>{% endfor %}</td>{% endfor %}
{% if r.jev %}<td class="small {{ 'bad' if row.jev and row.jev.bad }}">{{ row.jev.text if row.jev else 'failed' }}</td>{% endif %}</tr>
{% endfor %}</table>
</body></html>
""")


def render_report(results: dict) -> str:
    return _TEMPLATE.render(r=results, rows=_cells(results), pct=_pct, usd=_usd)
