"""Research-model benchmark: Claude vs OpenAI researchers, plus TypeSafe JEV on decisions.

Read-only with respect to the site: nothing here touches the knowledge base or ai_spend.
Everything (the planned calls, the answers, the metrics) lives in the results dict, which is
written to results.json and rendered to report.html in the caller's --out directory.
"""

import json
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

import httpx
import yaml
from jinja2 import Environment

from ingredientsbuddy.allergens import ALLERGENS, _hits, normalize_source
from ingredientsbuddy.budget import cost_of
from ingredientsbuddy.config import Settings
from ingredientsbuddy.jev import JevClient, decide
from ingredientsbuddy.llm import IngredientDraft, LLMUnavailable, Usage, _research_prompt
from ingredientsbuddy.references import verify_references

EFFORT = "medium"
MODEL_NAMES = ("haiku", "sonnet", "luna", "sol", "jev")
RESEARCHERS = ("haiku", "sonnet", "luna", "sol")
STRONG = ("sonnet", "sol")  # their consensus is the step reference where the key gives none
ALLERGEN_KEYS = [a.key for a in ALLERGENS]

# Rough planning numbers for --dry-run only (real runs report real usage).
CHARS_PER_TOKEN = 4
ASSUMED_RESEARCH_OUTPUT_TOKENS = 1500  # the draft plus medium-effort thinking
ASSUMED_ALIAS_TOKENS = (150, 30)
ASSUMED_JEV_OPINION_INPUT_TOKENS = 1800  # 14 questions over a short state
ASSUMED_JEV_SAME_INPUT_TOKENS = 150


class Researcher(Protocol):
    def research(self, name: str, context: str) -> tuple[IngredientDraft | None, Usage]: ...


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


# ---------------------------------------------------------------- scoring helpers


def flagged_allergens(draft: IngredientDraft) -> set[str]:
    """Allergen keys a draft flags, as production does: declared allergens and source materials both count."""
    terms = [normalize_source(t) for t in [*draft.allergens, *draft.source_materials]]
    return {a.key for a in ALLERGENS if any(any(_hits(a, t)) for t in terms)}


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


def _research_one(
    model: str, researcher: Researcher, name: str, repeat: int, settings: Settings, http: httpx.Client
) -> dict:
    start = time.perf_counter()
    draft: IngredientDraft | None = None
    failure: str | None = None
    cost = 0.0
    served: str | None = None
    try:
        draft, usage = researcher.research(name, "")
        cost = cost_of(usage, settings)
        served = usage.served_model
        if draft is None:
            failure = "no usable draft (refusal, truncation or schema failure)"
    except Exception as e:  # one bad call must never lose the paid results of the others
        failure = _failure_text(e)
    seconds = time.perf_counter() - start
    kept: list[dict] = []
    proposed = 0
    reference_error = None
    if draft is not None:
        proposed = len(draft.references)
        try:
            kept = [r.model_dump() for r in verify_references(draft.references, http)]
        except Exception as e:
            reference_error = _failure_text(e)
    return {
        "model": model,
        "name": name,
        "repeat": repeat,
        "draft": draft.model_dump() if draft else None,
        "failure": failure,
        "cost_usd": cost,
        "seconds": seconds,
        "served_model": served,
        "references_proposed": proposed,
        "references_kept": kept,
        "reference_error": reference_error,
    }


def _run_model(model, researcher, names, repeats, settings, http, runs: list, stop: threading.Event) -> None:
    """Appends each finished run to `runs` as it completes, so an interrupt keeps what was paid for."""
    for name in names:
        for r in range(1, repeats + 1):
            if stop.is_set():
                return
            runs.append(_research_one(model, researcher, name, r, settings, http))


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


def run_benchmark(
    expected: list[Expected],
    pairs: list[AliasPair],
    checkers: Checkers,
    repeats: int,
    settings: Settings,
    http: httpx.Client,
    on_update: Callable[[dict], None] | None = None,
) -> dict:
    """Run everything the checkers cover. Models run side by side (one thread each), each in order.

    `on_update(results)` is called after every model and phase and once more on the way out
    (including on KeyboardInterrupt), so whatever was paid for is always written by the caller.
    """
    names = [e.name for e in expected]
    order = {m: i for i, m in enumerate(checkers.researchers)}
    live_runs: list[dict] = []  # appended to by the model threads
    results: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repeats": repeats,
        "effort": EFFORT,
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

    def publish() -> None:
        results["runs"] = sorted(
            live_runs, key=lambda r: (order[r["model"]], names.index(r["name"]), r["repeat"])
        )
        results["metrics"] = compute_metrics(results)
        if on_update:
            on_update(results)

    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=max(1, len(checkers.researchers)))
    try:
        futures = [
            pool.submit(_run_model, m, r, names, repeats, settings, http, live_runs, stop)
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
            "role": e["expected_role"] or _consensus([d["default_role"] for d in mine]),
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
        flagged = flagged_allergens(IngredientDraft.model_validate(r["draft"]))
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
        sets = {frozenset(flagged_allergens(IngredientDraft.model_validate(r["draft"]))) for r in rs}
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
        "role": _flat_agreement([(r["draft"]["default_role"], refs[r["name"]]["role"]) for r in ok]),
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
    }


# ---------------------------------------------------------------- dry run


def plan(
    expected: list[Expected],
    pairs: list[AliasPair],
    models: list[str],
    repeats: int,
    settings: Settings,
) -> tuple[list[str], float]:
    """Planned calls and a rough cost estimate. Calls nothing."""
    ids = model_ids(settings)
    per_call_in = len(_research_prompt()) // CHARS_PER_TOKEN + 40
    lines, total = [], 0.0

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
                flagged = flagged_allergens(IngredientDraft.model_validate(d))
                lines.append(
                    {
                        "text": (
                            f"#{r['repeat']} step {d['step']}, {d['default_role']}, "
                            f"{'source unclear, ' if d['source_unclear'] else ''}"
                            f"allergens [{', '.join(sorted(flagged))}], "
                            f"label \"{d['short_label']}\", refs {len(r['references_kept'])}/{r['references_proposed']}"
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
<p>Generated {{ r.generated_at }}. Effort {{ r.effort }}, {{ r.repeats }} repeat(s). Allergen misses disqualify a model.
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
