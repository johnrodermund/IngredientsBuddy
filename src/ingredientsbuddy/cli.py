from datetime import UTC, datetime

import typer
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.off import OffClient
from ingredientsbuddy.products import recheck_wanted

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
