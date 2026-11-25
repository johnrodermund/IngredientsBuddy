import os
from datetime import UTC, datetime

import httpx
import typer
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.llm import ClaudeIngredientLLM, LLMUnavailable
from ingredientsbuddy.off import OffClient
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
    price_in, price_out = settings.prices_per_mtok[usage.model_id]
    cost = (
        usage.input_tokens * price_in
        + usage.output_tokens * price_out
        + usage.cache_read_tokens * price_in * 0.1
    ) / 1e6
    if draft is None:
        typer.echo("The model refused or returned no usable draft.", err=True)
    else:
        with httpx.Client() as http:
            draft.references = verify_references(draft.references, http)
        typer.echo(draft.model_dump_json(indent=2))
    typer.echo(f"cost: ${cost:.4f} ({usage.input_tokens} in, {usage.output_tokens} out)")
