import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import typer
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from ingredientsbuddy import origin_gold
from ingredientsbuddy.allergen_check import STRUCTURE_MODEL, make_check_client
from ingredientsbuddy.budget import Budget, cost_of
from ingredientsbuddy.categories import build_category_averages, load_category_averages
from ingredientsbuddy.config import Settings, get_settings
from ingredientsbuddy.embeddings import FastEmbedder
from ingredientsbuddy.kb_transfer import KbFormatError, export_kb, import_kb
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import ClaudeIngredientLLM, IngredientLLM, LLMUnavailable
from ingredientsbuddy.fdc import make_fdc_client
from ingredientsbuddy.models import WantedBarcode
from ingredientsbuddy.off import OffClient, normalize_barcode
from ingredientsbuddy.opendata import DEFAULT_OUT_DIR, export_open_data
from ingredientsbuddy.origin_check import run_origin_check
from ingredientsbuddy.products import recheck_wanted
from ingredientsbuddy.references import cfr_references, verify_references
from ingredientsbuddy.research import DualResearchLLM, api_key_env, make_research_llm, production_research_llm
from ingredientsbuddy.scan import rescore_all, rescore_products_with
from ingredientsbuddy.seeding import (
    GOLD_PATH,
    build_seed_list,
    estimate,
    import_gold,
    load_additive_names,
    load_seed_names,
    run_direct,
    sample_notice,
)
from ingredientsbuddy.source_check import run_source_check
from ingredientsbuddy.source_gold import draft_candidates, grade, load_gold, run_gold, worst_case_usd
from ingredientsbuddy.web.app import build_default_deps

app = typer.Typer(help="IngredientsBuddy admin commands.")

SEED_CSV = Path("data/seed_ingredients.csv")


@app.callback()
def main() -> None:
    """IngredientsBuddy admin commands."""


@app.command("recheck-wanted")
def recheck_wanted_cmd(limit: int = 100) -> None:
    """Re-check barcodes Open Food Facts lacked; drop those that now have ingredients."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        resolved = recheck_wanted(
            session, OffClient(settings), datetime.now(UTC), limit, fdc=make_fdc_client(settings)
        )
    typer.echo(f"resolved {resolved} wanted barcode(s)")


@app.command("fdc-coverage")
def fdc_coverage_cmd(limit: int = 500) -> None:
    """Read-only: how many wanted barcodes USDA FoodData Central has (most requested first)."""
    settings = get_settings()
    fdc = make_fdc_client(settings)
    if fdc is None:
        typer.echo("IB_FDC_API_KEY is not set", err=True)
        raise typer.Exit(1)
    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        barcodes = session.scalars(
            select(WantedBarcode.barcode)
            .order_by(WantedBarcode.times_requested.desc(), WantedBarcode.barcode)
            .limit(limit)
        ).all()
    checked = found = with_ingredients = 0
    for barcode in barcodes:
        try:
            candidates = normalize_barcode(barcode)
        except ValueError:
            continue
        result = fdc.lookup(candidates[0])  # lookup tries every padding itself
        if result.failed:
            # A failure is not a miss: stop rather than under-count (and leave the live
            # site's hourly request allowance alone).
            typer.echo(
                f"stopped: USDA unavailable or rate-limited after {checked} barcode(s); "
                f"found in USDA {found} (with ingredients {with_ingredients})",
                err=True,
            )
            raise typer.Exit(1)
        checked += 1
        if result.product is not None:
            found += 1
            with_ingredients += result.product.ingredients_text is not None
    typer.echo(f"checked {checked}, found in USDA {found} (with ingredients {with_ingredients})")


@app.command("research")
def research_cmd(name: str) -> None:
    """Research one ingredient with the site's research model; print the draft, its eCFR links and the cost."""
    settings = get_settings()
    _require_api_key(settings.research_model)
    try:
        draft, usage = production_research_llm(settings).research(name)
    except LLMUnavailable as e:
        typer.echo(f"research API unavailable: {e}", err=True)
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


def parquet_source(value: str) -> str:
    """A local file path or an https:// URL, as given; anything else is a bad option value."""
    if value.startswith("https://"):
        return value
    if "://" in value:
        raise typer.BadParameter("use an existing local file or an https:// URL (http:// and other schemes are refused)")
    if not Path(value).is_file():
        raise typer.BadParameter(f"file not found: {value}")
    return value


_PARQUET_HELP = "OFF food.parquet: a local file or an https:// URL (streamed, only the needed columns)"


@app.command("build-categories")
def build_categories_cmd(
    parquet: str = typer.Option(..., callback=parquet_source, help=_PARQUET_HELP),
    out: Path = Path("data/category_averages.csv"),
) -> None:
    """Build US category nutrition averages from the Open Food Facts Parquet export."""
    settings = get_settings()
    n = build_category_averages(parquet, out, settings.min_category_products, user_agent=settings.off_user_agent)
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


def _require_api_key(*model_ids: str) -> None:
    """Exit unless the API key of every model the command will call is set (keys come from env only)."""
    missing = sorted({api_key_env(m) for m in model_ids if not os.environ.get(api_key_env(m))})
    if missing:
        if len(missing) == 1:
            message = f"{missing[0]} is not set; export it and try again."
        else:
            message = f"{' and '.join(missing)} are not set; export them and try again."
        typer.echo(message, err=True)
        raise typer.Exit(1)


def _seed_models(settings: Settings) -> tuple[str, str]:
    return settings.research_model, settings.seed_second_model


def _seed_llm(settings: Settings) -> DualResearchLLM:
    """Seeding asks both models about every name (Task 19): the research model first, then the second."""
    return DualResearchLLM(
        make_research_llm(settings, settings.research_model),
        make_research_llm(settings, settings.seed_second_model),
    )


def _knowledge_base(session: Session, settings: Settings, llm: IngredientLLM | None = None) -> KnowledgeBase:
    """Knowledge base for CLI commands: the production research model unless `llm` is given."""
    return KnowledgeBase(
        session,
        FastEmbedder(),
        llm if llm is not None else production_research_llm(settings),
        Budget(session, settings),
        settings,
        verifier=_verifier,
    )


def _verifier(refs):
    with httpx.Client() as http:
        return verify_references(refs, http)


@app.command("build-seed-list")
def build_seed_list_cmd(
    parquet: str = typer.Option(..., callback=parquet_source, help=_PARQUET_HELP),
    out: Path = SEED_CSV,
    top: int = typer.Option(2000, min=1, help="keep the N most common names in total"),
    additives_taxonomy: str | None = typer.Option(
        None,
        callback=lambda v: parquet_source(v) if v else v,
        help="OFF additives taxonomy JSON (English names): a local file or an https:// URL",
    ),
) -> None:
    """Write the seed list: the N most common US additives and ingredients in total (default 2000)."""
    names = (
        load_additive_names(additives_taxonomy, get_settings().off_user_agent) if additives_taxonomy else None
    )
    n = build_seed_list(parquet, out, top, additive_names=names, user_agent=get_settings().off_user_agent)
    typer.echo(f"wrote {n} names to {out}")


@app.command("seed-estimate")
def seed_estimate_cmd(sample: int = 25, seed_csv: Path = SEED_CSV) -> None:
    """Research a sample of unknown names with both seeding models for real; project the cost of the rest."""
    settings = get_settings()
    _require_api_key(*_seed_models(settings))
    typer.echo(sample_notice(sample))
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            kb = _knowledge_base(session, settings, _seed_llm(settings))
            est = estimate(kb, load_seed_names(seed_csv), sample)
    finally:
        engine.dispose()
    if not est.reliable:
        typer.echo("warning: the sample stopped early; this projection is unreliable.", err=True)
    typer.echo(f"sampled {est.sampled} names, mean ${est.mean_usd:.4f} each (both models)")
    typer.echo(f"{est.remaining} names remain")
    typer.echo(f"projected cost: ${est.projected_usd:.2f}")


@app.command("seed")
def seed_cmd(
    max_usd: float = typer.Option(..., help="Stop once spend reaches this"),
    concurrency: int = 4,
    seed_csv: Path = SEED_CSV,
) -> None:
    """Research the unknown seed names with both seeding models, up to a spend cap.

    Run `ib import-gold` first so the gold names are skipped. Names the two models disagree on
    are stored with a note and listed under "Needs review" on the admin page.
    """
    settings = get_settings()
    _require_api_key(*_seed_models(settings))
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            kb = _knowledge_base(session, settings, _seed_llm(settings))
            report = run_direct(kb, load_seed_names(seed_csv), max_usd, concurrency)
    finally:
        engine.dispose()
    typer.echo(
        f"researched {report.researched}, pending {report.pending}, known {report.skipped_known}, "
        f"spent ${report.spent_usd:.2f}" + (f", stopped: {report.stopped}" if report.stopped else "")
    )
    if report.answered_alone:
        alone = ", ".join(f"{label} {n}" for label, n in report.answered_alone.items())
        typer.echo(f"answered by one model only (the other gave no answer): {alone}")


@app.command("import-gold")
def import_gold_cmd(
    path: Path = typer.Option(GOLD_PATH, exists=True, dir_okay=False, help="Gold set (JSON lines)"),
) -> None:
    """Store the gold records not already known (status ai, no AI calls). Run before `ib seed`."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            kb = KnowledgeBase(session, FastEmbedder(), _NoResearchLLM(), Budget(session, settings), settings)
            stored = import_gold(kb, path)
    finally:
        engine.dispose()
    typer.echo(f"stored {stored} gold ingredient(s)")


class _NoResearchLLM:
    """import-gold never researches: any call is a bug, so it fails loudly instead of spending."""

    def research(self, name: str):
        raise RuntimeError("import-gold must not call a research model")

    def same_ingredient(self, a: str, b: str):
        raise RuntimeError("import-gold must not call a research model")


@app.command("retry-pending")
def retry_pending_cmd(limit: int = 100) -> None:
    """Research ingredients that are still pending_research (stops when the daily budget runs out)."""
    settings = get_settings()
    _require_api_key(settings.research_model)
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            filled = _knowledge_base(session, settings).retry_pending(limit)
    finally:
        engine.dispose()
    typer.echo(f"filled {filled} pending ingredient(s)")


def _label_knowledge_base(session: Session, settings: Settings) -> KnowledgeBase:
    """Knowledge base for label backfill: the site's research model, the real budget, no link checks."""
    return KnowledgeBase(
        session,
        FastEmbedder(),
        production_research_llm(settings),
        Budget(session, settings),
        settings,
    )


@app.command("backfill-labels")
def backfill_labels_cmd(limit: int = typer.Option(100, min=1)) -> None:
    """Research the plain-word label of ingredients that lack one, with the site's research model.

    Only the label is written. Stops when the daily budget runs out. Products using a newly
    labelled ingredient are rebuilt with the no-AI rescore path, so they stay listed.
    """
    settings = get_settings()
    _require_api_key(settings.research_model)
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


KB_PATH = Path("data/kb.jsonl")


@app.command("export-kb")
def export_kb_cmd(out: Path = KB_PATH) -> None:
    """Write the ai and reviewed ingredients (with aliases) to a portable JSON-lines file."""
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            n = export_kb(session, out)
    finally:
        engine.dispose()
    typer.echo(f"wrote {n} ingredient(s) to {out}")


@app.command("import-kb")
def import_kb_cmd(path: Path = typer.Option(KB_PATH, exists=True, dir_okay=False)) -> None:
    """Upsert ingredients from an export-kb file; reviewed rows are never replaced by AI rows.

    Rescores every stored product afterwards when anything changed (no AI calls).
    """
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            try:
                report = import_kb(session, FastEmbedder(), path)
            except KbFormatError as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(1) from e
            typer.echo(
                f"inserted {report.inserted}, updated {report.updated}, "
                f"skipped-reviewed {report.skipped_reviewed}, alias-conflicts {report.alias_conflicts}"
            )
            if report.changed:
                typer.echo(f"rescored {rescore_all(session, build_default_deps())} product(s)")
    finally:
        engine.dispose()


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


source_gold_app = typer.Typer(help="Gold set for the ingredient source web check (see benchmark/gold-sources/README.md).")
app.add_typer(source_gold_app, name="source-gold")
SOURCE_GOLD_CANDIDATES = Path("benchmark/gold-sources/candidates.jsonl")


@source_gold_app.command("draft")
def source_gold_draft_cmd(
    n: int = typer.Option(30, "--n", min=1, help="About how many products"),
    out: Path = typer.Option(SOURCE_GOLD_CANDIDATES, dir_okay=False, help="Where to write the candidates"),
) -> None:
    """Draft gold candidates from the products in IB_DATABASE_URL (reads only; no AI calls).

    Each ingredient gets "expected": null for the owner to fill. Never overwrites an existing file.
    """
    if out.exists():
        typer.echo(f"{out} already exists; move it away or pass another --out.", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            rows = draft_candidates(session, n)
    finally:
        engine.dispose()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    kinds = Counter(r["kind"] for r in rows)
    typer.echo(f"wrote {len(rows)} candidate(s) to {out} ({kinds['label']} label, {kinds['open']} open)")


@source_gold_app.command("eval")
def source_gold_eval_cmd(
    model: str = typer.Option(..., help="Search model id for the check (a priced claude-* id)"),
    gold: Path = typer.Option(..., exists=True, dir_okay=False, help="The filled gold set (gold.jsonl)"),
    out: Path | None = typer.Option(None, dir_okay=False, help="Also write the report here as JSON"),
) -> None:
    """Run the REAL source web check on every gold product and grade it. Spends money.

    Prints the worst-case cost first; then runs without asking. The key comes from ANTHROPIC_API_KEY.
    """
    settings = get_settings()
    if not model.startswith("claude-") or model not in settings.prices_per_mtok:
        typer.echo(f"{model} is not a priced claude-* model (see prices_per_mtok); the check could not count its cost.",
                   err=True)
        raise typer.Exit(1)
    try:
        records = load_gold(gold)
    except (ValueError, KeyError) as e:
        typer.echo(f"refusing to run: {e}", err=True)
        raise typer.Exit(1) from e
    _require_api_key(model, STRUCTURE_MODEL)
    worst = worst_case_usd(settings, model, len(records))
    typer.echo(f"{len(records)} check(s) with {model}: worst case ${worst:.2f} (usually far less)")
    settings = settings.model_copy(update={"source_check_model": model})
    client = make_check_client(settings)
    outcomes, failed = run_gold(records, lambda facts, scope: run_source_check(client, settings, facts, scope))
    report = grade(records, outcomes)
    report["model"] = model
    report["failed"] = {code: error for code, (error, _) in failed.items()}
    report["cost_usd"] += sum(cost for _, cost in failed.values())
    runs = report["checks"] + len(failed)
    report["cost_per_check"] = report["cost_usd"] / runs if runs else 0.0
    typer.echo(
        f"correct {report['correct']}, wrong source {report['wrong_source']}, missed {report['missed']}, "
        f"false found {report['false_found']} ({report['checks']} check(s) graded)"
    )
    for row in report["wrong"] + report["false"]:
        typer.echo(f"  {row['barcode']} {row['ingredient']}: claimed {row['source_material']}, "
                   f"expected {row['expected']} ({', '.join(row['urls'])})")
    if failed:
        typer.echo(f"failed {len(failed)}: " + "; ".join(f"{code} ({error})" for code, error in report["failed"].items()))
    typer.echo(f"cost ${report['cost_usd']:.2f} (${report['cost_per_check']:.4f} per check)")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}")


ORIGIN_GOLD_CANDIDATES = Path("benchmark/gold-origins/candidates.jsonl")


@app.command("draft-origin-gold")
def draft_origin_gold_cmd(
    out: Path = typer.Option(ORIGIN_GOLD_CANDIDATES, dir_okay=False, help="Where to write the candidates"),
    limit: int = typer.Option(60, "--limit", min=1, help="At most this many products"),
) -> None:
    """Draft origin gold candidates from the products in IB_DATABASE_URL (reads only; no AI calls).

    Every subject gets "expected": null for the owner to fill (see benchmark/gold-origins/README.md).
    Never overwrites an existing file.
    """
    if out.exists():
        typer.echo(f"{out} already exists; move it away or pass another --out.", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        with Session(engine) as session:
            rows = origin_gold.draft_candidates(session, limit)
    finally:
        engine.dispose()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    typer.echo(f"wrote {len(rows)} candidate(s) to {out}")


def _origin_claim_line(row: dict) -> str:
    key = f" ({row['place_key']})" if row["place_key"] else " (no place key)"
    expected = f"expected {', '.join(row['expected'])}" if row["expected"] else "nobody states it"
    return f"  {row['barcode']} {row['subject']}: claimed {row['kind']} {row['claimed']}{key}, {expected} ({row['url']})"


@app.command("eval-origin-gold")
def eval_origin_gold_cmd(
    gold: Path = typer.Argument(..., exists=True, dir_okay=False, help="The answered gold set (JSON lines)"),
    yes: bool = typer.Option(False, "--yes", help="Run it: the real check spends money"),
    model: str | None = typer.Option(None, help="Search model id (default: IB_ORIGIN_CHECK_MODEL)"),
    out: Path | None = typer.Option(None, dir_okay=False, help="Also write the report here as JSON"),
) -> None:
    """Run the REAL origin web check on every answered gold product and grade it. Spends money.

    Prints the worst-case cost first and runs only with --yes. Records with an unanswered subject are
    skipped. The key comes from ANTHROPIC_API_KEY.
    """
    settings = get_settings()
    model = model or settings.origin_check_model
    if not model.startswith("claude-") or model not in settings.prices_per_mtok:
        typer.echo(f"{model} is not a priced claude-* model (see prices_per_mtok); the check could not count its cost.",
                   err=True)
        raise typer.Exit(1)
    try:
        records = origin_gold.load_gold(gold)
    except ValueError as e:
        typer.echo(f"refusing to run: {e}", err=True)
        raise typer.Exit(1) from e
    lines = sum(1 for line in gold.read_text(encoding="utf-8").splitlines() if line.strip())
    typer.echo(f"{len(records)} answered record(s), {lines - len(records)} skipped (not answered yet)")
    worst = origin_gold.worst_case_usd(settings, model, len(records))
    typer.echo(f"{len(records)} check(s) with {model}: worst case ${worst:.2f} (usually far less)")
    if not yes:
        typer.echo("Not run: this calls the real check and spends money. Pass --yes to run it.", err=True)
        raise typer.Exit(1)
    _require_api_key(model, STRUCTURE_MODEL)
    settings = settings.model_copy(update={"origin_check_model": model})
    client = make_check_client(settings)
    report = origin_gold.run_gold(records, lambda facts, scope: run_origin_check(client, settings, facts, scope))
    report["model"] = model
    typer.echo(f"wrong places claimed {report['wrong']}")
    typer.echo(f"same country, different place {report['same_country']}")
    typer.echo(f"found where nobody states it {report['found_on_none']}, correct {report['correct']}, "
               f"missed {report['missed']} ({report['checks']} check(s) graded)")
    sections = [
        ("wrong_claims", "wrong places claimed (the number that matters most):"),
        ("same_country_claims", "same country, different place (not counted as correct):"),
        ("found_on_none_claims", "found where nobody states it:"),
        ("correct_claims", "correct:"),
    ]
    for key, heading in sections:
        if report[key]:
            typer.echo(heading)
            for row in report[key]:
                typer.echo(_origin_claim_line(row))
    if report["missed_answers"]:
        typer.echo("missed (stated, but no claim of that place; the check keeps only places stated right after an "
                   "origin cue):")
        for row in report["missed_answers"]:
            typer.echo(f"  {row['barcode']} {row['subject']}: expected {row['kind']} {row['expected']}, not claimed")
    if report["failed"]:
        typer.echo(f"failed {len(report['failed'])}: "
                   + "; ".join(f"{code} ({error})" for code, error in report["failed"].items()))
    typer.echo(f"cost ${report['cost_usd']:.2f} (${report['cost_per_check']:.4f} per check)")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        typer.echo(f"wrote {out}")
