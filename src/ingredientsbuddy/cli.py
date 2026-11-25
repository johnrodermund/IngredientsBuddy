import typer

app = typer.Typer(help="IngredientsBuddy admin commands.")


@app.callback()
def main() -> None:
    """IngredientsBuddy admin commands."""
