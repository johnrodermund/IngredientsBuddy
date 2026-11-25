from typer.testing import CliRunner

from ingredientsbuddy.cli import app


def test_research_without_api_key_exits_cleanly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = CliRunner().invoke(app, ["research", "maltodextrin"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_seed_commands_without_api_key_exit_cleanly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for args in (["seed-estimate"], ["seed", "--max-usd", "1"], ["seed-batch", "submit", "--max-usd", "1"],
                 ["seed-batch", "collect", "b1"], ["retry-pending"]):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1, args
        assert "ANTHROPIC_API_KEY is not set" in result.output
