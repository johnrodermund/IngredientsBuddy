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


def test_seed_batch_submit_refuses_unreliable_estimate(monkeypatch):
    from ingredientsbuddy import cli
    from ingredientsbuddy.seeding import Estimate

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setattr(cli, "load_seed_names", lambda p: ["a", "b"])
    monkeypatch.setattr(cli, "_knowledge_base", lambda session, settings: None)
    monkeypatch.setattr(cli, "estimate", lambda kb, names, sample: Estimate(0, 0.0, 2, 0.0, 0.0, False))

    def no_submit(*a, **k):
        raise AssertionError("must not submit")

    monkeypatch.setattr(cli, "submit_batch", no_submit)
    result = CliRunner().invoke(app, ["seed-batch", "submit", "--max-usd", "1"])
    assert result.exit_code == 1
    assert "unreliable" in result.output
    assert "Researching 25 names directly" in result.output
