from typer.testing import CliRunner

from ingredientsbuddy.cli import app


def test_research_without_api_key_exits_cleanly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = CliRunner().invoke(app, ["research", "maltodextrin"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
