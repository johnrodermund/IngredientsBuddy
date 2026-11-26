import os
from datetime import UTC, datetime
from pathlib import Path

import anthropic
import httpx
import typer
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ingredientsbuddy.budget import Budget, cost_of
from ingredientsbuddy.categories import build_category_averages, load_category_averages
from ingredientsbuddy.config import Settings, get_settings
from ingredientsbuddy.embeddings import FastEmbedder
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import ClaudeIngredientLLM, LLMUnavailable
from ingredientsbuddy.off import OffClient
from ingredientsbuddy.opendata import DEFAULT_OUT_DIR, export_open_data
from ingredientsbuddy.parsing import normalize_name
from ingredientsbuddy.products import recheck_wanted
from ingredientsbuddy.references import cfr_references, verify_references
from ingredientsbuddy.scan import rescore_all, rescore_products_with
from ingredientsbuddy.seeding import (
    build_seed_list,
    collect_batch,
    estimate,
    is_known,
    load_additive_names,
    load_seed_names,
    run_direct,
    sample_notice,
    submit_batch,
)
from ingredientsbuddy.web.app import build_default_deps

app = typer.Typer(help="IngredientsBuddy admin commands.")
seed_batch_app = typer.Typer(help="Seed the knowledge base through the Message Batches API (half price).")
app.add_typer(seed_batch_app, name="seed-batch")

SEED_CSV = Path("data/seed_ingredients.csv")
BATCH_MAP = Path("data/seed_batch_map.json")


@app.callback()
def main() -> None:
    """IngredientsBuddy admin commands."""


@app.command("recheck-wanted")
def recheck_wanted_cmd(limit: int = 100) -> None:
    """Re-check barcodes Open Food Facts lacked; drop those that now have ingredients."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        resolved = recheck_wanted(session, OffClient(settings), datetime.now(UTC), limit)
    typer.echo(f"resolved {resolved} wanted barcode(s)")


@app.command("research")
def research_cmd(name: str) -> None:
    """Research one ingredient with Claude and print the draft, its checked eCFR links and the cost."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        typer.echo("ANTHROPIC_API_KEY is not set; export it and try again.", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    try:
        draft, usage = ClaudeIngredientLLM(settings).research(name)
    except LLMUnavailable as e:
        typer.echo(f"Claude API unavailable: {e}", err=True)
        raise typer.Exit(1) from e
    cost = cost_of(usage, settings)
    typer.echo(f"cost: ${cost:.4f} ({usage.input_tokens} in, {usage.output_tokens} out)", err=True)
    if draft is None:
        typer.echo("The model refused or returned no usable draft.", err=True)
        raise typer.Exit(2)
    typer.echo(draft.model_dump_json(indent=2))
    with httpx.Client() as http:
        for ref in verify_references(cfr_references(draft.cfr_sections), http):
            note = " (link not checked)" if ref.check == "unverified-structural" else ""
            typer.echo(f"reference: {ref.title} {ref.url}{note}")


@app.command("build-categories")
def build_categories_cmd(
    parquet: Path = typer.Option(..., exists=True, dir_okay=False, help="OFF food.parquet"),
    out: Path = Path("data/category_averages.csv"),
) -> None:
    """Build US category nutrition averages from the Open Food Facts Parquet export."""
    settings = get_settings()
    n = build_category_averages(parquet, out, settings.min_category_products)
    typer.echo(f"wrote {n} categories to {out}")


@app.command("load-categories")
def load_categories_cmd(csv_path: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """Replace the category averages in the database with a built CSV."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        n = load_category_averages(session, csv_path)
    typer.echo(f"loaded {n} categories")


@app.command("export-open-data")
def export_open_data_cmd(
    out: Path = typer.Option(DEFAULT_OUT_DIR, help="Directory for the zip"),
) -> None:
    """Write the open-data zip (ingredients, category averages, rules, licence, README)."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            path = export_open_data(session, out)
    finally:
        engine.dispose()
    typer.echo(f"wrote {path}")


def _require_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        typer.echo("ANTHROPIC_API_KEY is not set; export it and try again.", err=True)
        raise typer.Exit(1)


def _knowledge_base(session: Session, settings: Settings) -> KnowledgeBase:
    return KnowledgeBase(
        session,
        FastEmbedder(),
        ClaudeIngredientLLM(settings),
        Budget(session, settings),
        settings,
        verifier=_verifier,
    )


def _verifier(refs):
    with httpx.Client() as http:
        return verify_references(refs, http)


@app.command("build-seed-list")
def build_seed_list_cmd(
    parquet: Path = typer.Option(..., exists=True, dir_okay=False, help="OFF food.parquet"),
    out: Path = SEED_CSV,
    top: int = 3000,
    additives_taxonomy: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="OFF additives taxonomy JSON (English names)"
    ),
) -> None:
    """Write the seed list: every US additive plus the top N US ingredients."""
    names = load_additive_names(additives_taxonomy) if additives_taxonomy else None
    n = build_seed_list(parquet, out, top, additive_names=names)
    typer.echo(f"wrote {n} names to {out}")


@app.command("seed-estimate")
def seed_estimate_cmd(sample: int = 25, seed_csv: Path = SEED_CSV) -> None:
    """Research a sample of unknown names for real and project the cost of the rest."""
    _require_api_key()
    settings = get_settings()
    typer.echo(sample_notice(sample))
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            est = estimate(_knowledge_base(session, settings), load_seed_names(seed_csv), sample)
    finally:
        engine.dispose()
    if not est.reliable:
        typer.echo("warning: the sample stopped early; this projection is unreliable.", err=True)
    typer.echo(f"sampled {est.sampled} names, mean ${est.mean_usd:.4f} each")
    typer.echo(f"{est.remaining} names remain")
    typer.echo(f"projected direct cost: ${est.projected_usd:.2f}")
    typer.echo(f"projected batch cost:  ${est.projected_batch_usd:.2f}")


@app.command("seed")
def seed_cmd(
    max_usd: float = typer.Option(..., help="Stop once spend reaches this"),
    concurrency: int = 4,
    seed_csv: Path = SEED_CSV,
) -> None:
    """Research the unknown seed names directly, up to a spend cap."""
    _require_api_key()
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            report = run_direct(
                _knowledge_base(session, settings), load_seed_names(seed_csv), max_usd, concurrency
            )
    finally:
        engine.dispose()
    typer.echo(
        f"researched {report.researched}, pending {report.pending}, known {report.skipped_known}, "
        f"spent ${report.spent_usd:.2f}" + (f", stopped: {report.stopped}" if report.stopped else "")
    )


@seed_batch_app.command("submit")
def seed_batch_submit_cmd(
    max_usd: float = typer.Option(..., help="Refuse if the projected batch cost is over this"),
    sample: int = 25,
    seed_csv: Path = SEED_CSV,
    map_path: Path = BATCH_MAP,
) -> None:
    """Submit the unknown seed names as one batch (the cost is projected from a small direct sample)."""
    _require_api_key()
    settings = get_settings()
    names = load_seed_names(seed_csv)
    typer.echo(sample_notice(sample))
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            kb = _knowledge_base(session, settings)
            est = estimate(kb, names, sample)
            if not est.reliable:
                typer.echo(
                    f"the sample stopped early ({est.sampled} of {sample} names); the cost projection "
                    "is unreliable, so nothing was submitted. Try again later.",
                    err=True,
                )
                raise typer.Exit(1)
            typer.echo(f"projected batch cost: ${est.projected_batch_usd:.2f} for {est.remaining} names")
            if est.projected_batch_usd > max_usd:
                typer.echo(f"over --max-usd ${max_usd:.2f}; nothing submitted.", err=True)
                raise typer.Exit(1)
            unknown = [n for n in names if not is_known(session, normalize_name(n))]
    finally:
        engine.dispose()
    batch_id = submit_batch(anthropic.Anthropic(), unknown, settings, map_path)
    typer.echo(f"submitted batch {batch_id}; names map written to {map_path}")


@seed_batch_app.command("collect")
def seed_batch_collect_cmd(batch_id: str, map_path: Path = BATCH_MAP) -> None:
    """Store the results of a finished batch."""
    _require_api_key()
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            report = collect_batch(
                _knowledge_base(session, settings), anthropic.Anthropic(), batch_id, map_path
            )
    finally:
        engine.dispose()
    typer.echo(f"stored {report.researched}, pending {report.pending}, spent ${report.spent_usd:.2f}")


@app.command("retry-pending")
def retry_pending_cmd(limit: int = 100) -> None:
    """Research ingredients that are still pending_research (stops when the daily budget runs out)."""
    _require_api_key()
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            filled = _knowledge_base(session, settings).retry_pending(limit)
    finally:
        engine.dispose()
    typer.echo(f"filled {filled} pending ingredient(s)")


def _label_knowledge_base(session: Session, settings: Settings) -> KnowledgeBase:
    """Knowledge base whose research uses the cheap model (same request builder, same budget)."""
    return KnowledgeBase(
        session,
        FastEmbedder(),
        ClaudeIngredientLLM(settings, model_id=settings.haiku_model_id),
        Budget(session, settings),
        settings,
    )


@app.command("backfill-labels")
def backfill_labels_cmd(limit: int = typer.Option(100, min=1)) -> None:
    """Research the plain-word label of ingredients that lack one, with the cheap model.

    Only the label is written. Stops when the daily budget runs out. Products using a newly
    labelled ingredient are rebuilt with the no-AI rescore path, so they stay listed.
    """
    _require_api_key()
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            deps = build_default_deps()
            labelled = _label_knowledge_base(session, settings).backfill_labels(
                limit, rescore=lambda iid: rescore_products_with(session, deps, iid)
            )
    finally:
        engine.dispose()
    typer.echo(f"labelled {labelled} ingredient(s)")


@app.command("rescore-all")
def rescore_all_cmd() -> None:
    """Rebuild every stored product result with the current rules (no AI calls, no OFF calls).

    Run after an update that changes scoring/rules.yaml. A product that fails is logged and skipped.
    """
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            n = rescore_all(session, build_default_deps())
    finally:
        engine.dispose()
    typer.echo(f"rescored {n} product(s)")


# Same names as benchmark.MODEL_NAMES (a test keeps them equal). The benchmark, OpenAI and TypeSafe
# modules are imported only inside the benchmark command, so every other command stays independent of them.
BENCHMARK_MODELS = ("haiku", "sonnet", "luna", "sol", "jev")
BENCHMARK_INGREDIENTS = Path("benchmark/ingredients.yaml")
BENCHMARK_ALIAS_PAIRS = Path("benchmark/alias_pairs.yaml")
_KEY_VARS = {
    "haiku": "ANTHROPIC_API_KEY",
    "sonnet": "ANTHROPIC_API_KEY",
    "luna": "OPENAI_API_KEY",
    "sol": "OPENAI_API_KEY",
    "jev": "TYPESAFE_API_KEY",
}


def _benchmark_checkers(models: list[str], settings: Settings, arm: str):
    """Real clients for the chosen models and arm. Tests replace this; nothing else here calls an API.

    Claude runs use no server-side fallbacks (so "sonnet" really is Sonnet) and the same
    16000-token output cap as OpenAI. Arm v1 sends the old prompt and schema, v2 the new ones.
    """
    from ingredientsbuddy.benchmark import DRAFT_TYPES, EFFORT, PROMPT_FILES, Checkers, model_ids
    from ingredientsbuddy.jev import JevClient
    from ingredientsbuddy.llm import research_prompt
    from ingredientsbuddy.llm_openai import MAX_OUTPUT_TOKENS, OpenAIIngredientLLM

    ids = model_ids(settings)
    shape = {"draft_type": DRAFT_TYPES[arm], "system": research_prompt(PROMPT_FILES[arm])}
    researchers = {
        m: (
            ClaudeIngredientLLM(settings, model_id=ids[m], fallbacks=False, max_tokens=MAX_OUTPUT_TOKENS, **shape)
            if m in ("haiku", "sonnet")
            else OpenAIIngredientLLM(ids[m], EFFORT, settings, **shape)
        )
        for m in models
        if m != "jev"
    }
    alias_haiku = (
        ClaudeIngredientLLM(settings, fallbacks=False, max_tokens=MAX_OUTPUT_TOKENS) if "haiku" in models else None
    )
    return Checkers(researchers, JevClient(settings) if "jev" in models else None, alias_haiku)


@app.command("benchmark")
def benchmark_cmd(
    models: str = typer.Option(",".join(BENCHMARK_MODELS), help="Comma list of haiku,sonnet,luna,sol,jev"),
    repeats: int = typer.Option(2, min=1),
    out: Path = Path("benchmark/results/"),
    ingredients: Path = BENCHMARK_INGREDIENTS,
    alias_pairs: Path = BENCHMARK_ALIAS_PAIRS,
    gold: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Score against a gold set (benchmark/gold/gold.jsonl) instead of the YAML keys; the names in "
        "prompt_examples.txt beside it are left out. No alias pairs are run.",
    ),
    arm: str = typer.Option("v2", help="v1: the old prompt and schema; v2: the new ones"),
    references: bool = typer.Option(True, "--references/--no-references", help="Check reference links (network)"),
    dry_run: bool = typer.Option(False, help="Print the planned calls and a cost estimate; call nothing"),
) -> None:
    """Compare research models (and JEV on decisions). Never writes to the knowledge base.

    With the YAML keys, makes real API calls only once both say `confirmed: true`. Run with
    --dry-run first: it prints the planned calls and a rough cost estimate (about $2 for the
    default 31 names x 2 repeats x 4 models; real cost depends on actual tokens).
    """
    from ingredientsbuddy.benchmark import (
        ARMS,
        MODEL_NAMES,
        expected_from_gold,
        load_alias_pairs,
        load_gold,
        load_ingredients,
        load_prompt_examples,
        plan,
        run_benchmark,
        write_results,
    )

    chosen = [m.strip() for m in models.split(",") if m.strip()]
    if bad := [m for m in chosen if m not in MODEL_NAMES]:
        typer.echo(f"unknown model(s) {bad}; choose from {', '.join(MODEL_NAMES)}", err=True)
        raise typer.Exit(1)
    if arm not in ARMS:
        typer.echo(f"unknown arm {arm!r}; choose from {', '.join(ARMS)}", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    gold_records, skipped = None, []
    if gold is not None:
        examples_path = gold.parent / "prompt_examples.txt"
        examples = load_prompt_examples(examples_path) if examples_path.exists() else set()
        gold_records, skipped = load_gold(gold, exclude=examples)
        expected, pairs = expected_from_gold(gold_records), []
        ing_ok = alias_ok = True  # the gold set carries the owner's rulings; no YAML confirmation applies
        typer.echo(f"gold set: {len(expected)} names scored, {len(skipped)} prompt example(s) excluded")
    else:
        ing_ok, expected = load_ingredients(ingredients)
        alias_ok, pairs = load_alias_pairs(alias_pairs)
    if dry_run:
        lines, _ = plan(expected, pairs, chosen, repeats, settings, arm)
        for line in lines:
            typer.echo(line)
        typer.echo("dry run: nothing was called")
        return
    unconfirmed = [str(p) for p, ok in ((ingredients, ing_ok), (alias_pairs, alias_ok)) if not ok]
    if unconfirmed:
        typer.echo(
            f"refusing to run: {', '.join(unconfirmed)} not marked `confirmed: true`. "
            "Check the expected values, set confirmed: true, and try again.",
            err=True,
        )
        raise typer.Exit(1)
    if missing := sorted({_KEY_VARS[m] for m in chosen if not os.environ.get(_KEY_VARS[m])}):
        typer.echo(f"{', '.join(missing)} not set; export it and try again.", err=True)
        raise typer.Exit(1)
    # results.json and report.html are rewritten after every model and phase, and on the way out of an
    # interrupt or crash, so paid results are never lost.
    with httpx.Client() as http:
        results = run_benchmark(
            expected, pairs, _benchmark_checkers(chosen, settings, arm), repeats, settings, http,
            on_update=lambda partial: write_results(partial, out),
            arm=arm, references=references, gold=gold_records, excluded=skipped,
        )
    json_path, html_path = out / "results.json", out / "report.html"
    total = sum(m["total_cost_usd"] for m in results["metrics"]["models"].values())
    typer.echo(f"researcher cost ${total:.4f}; wrote {json_path} and {html_path}")
