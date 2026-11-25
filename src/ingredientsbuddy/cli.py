import os
from datetime import UTC, datetime
from pathlib import Path

import httpx
import typer
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ingredientsbuddy.budget import cost_of
from ingredientsbuddy.categories import build_category_averages, load_category_averages
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.llm import ClaudeIngredientLLM, LLMUnavailable
from ingredientsbuddy.off import OffClient
from ingredientsbuddy.opendata import DEFAULT_OUT_DIR, export_open_data
from ingredientsbuddy.products import recheck_wanted
from ingredientsbuddy.references import verify_references

app = typer.Typer(help="IngredientsBuddy admin commands.")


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
    """Research one ingredient with Claude and print the draft (references verified) and cost."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        typer.echo("ANTHROPIC_API_KEY is not set; export it and try again.", err=True)
        raise typer.Exit(1)
    settings = get_settings()
    try:
        draft, usage = ClaudeIngredientLLM(settings).research(name, "")
    except LLMUnavailable as e:
        typer.echo(f"Claude API unavailable: {e}", err=True)
        raise typer.Exit(1) from e
    cost = cost_of(usage, settings)
    typer.echo(f"cost: ${cost:.4f} ({usage.input_tokens} in, {usage.output_tokens} out)", err=True)
    if draft is None:
        typer.echo("The model refused or returned no usable draft.", err=True)
        raise typer.Exit(2)
    with httpx.Client() as http:
        draft.references = verify_references(draft.references, http)
    typer.echo(draft.model_dump_json(indent=2))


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
