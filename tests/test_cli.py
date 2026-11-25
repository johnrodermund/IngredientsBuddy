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


def test_rescore_all_command(session, monkeypatch):
    from fakes import FakeBudget, FakeLLM
    from test_scan import BREAD, DRAFTS, NOW, make_deps
    import json
    from pathlib import Path

    import httpx
    import respx

    from ingredientsbuddy import cli
    from ingredientsbuddy.models import Product
    from ingredientsbuddy.scan import run_scan

    data = json.loads((Path(__file__).parent / "fixtures" / "off_bread.json").read_text())
    deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
    with respx.mock:
        respx.get(f"https://world.openfoodfacts.org/api/v2/product/{BREAD}.json").mock(
            return_value=httpx.Response(200, json=data)
        )
        run_scan(session, deps, BREAD, NOW)
    session.get(Product, BREAD).rules_version = "old"
    session.commit()
    monkeypatch.setattr(cli, "build_default_deps", lambda: deps)
    result = CliRunner().invoke(app, ["rescore-all"])
    assert result.exit_code == 0, result.output
    assert "rescored 1 product(s)" in result.output
    session.expire_all()
    assert session.get(Product, BREAD).rules_version == deps.rules.version


def test_backfill_labels_command(session, monkeypatch):
    from fakes import FakeBudget, FakeEmbedder, FakeLLM
    from sqlalchemy import select

    from ingredientsbuddy import cli
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.knowledge import KnowledgeBase
    from ingredientsbuddy.models import Ingredient

    for name, label in (("salt", "seasoning"), ("aa", None), ("bb", None), ("cc", None)):
        session.add(Ingredient(canonical_name=name, status="ai", step=2, default_role="functional",
                               short_label=label))
    session.commit()
    llm = FakeLLM()

    def fake_kb(s, settings):
        return KnowledgeBase(s, FakeEmbedder(), llm, FakeBudget(), get_settings())

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setattr(cli, "_label_knowledge_base", fake_kb)
    rescored = []
    monkeypatch.setattr(cli, "build_default_deps", lambda: "deps")
    monkeypatch.setattr(cli, "rescore_products_with", lambda s, deps, iid: rescored.append((deps, iid)))
    result = CliRunner().invoke(app, ["backfill-labels", "--limit", "2"])
    assert result.exit_code == 0, result.output
    assert "labelled 2 ingredient(s)" in result.output
    assert [c[1] for c in llm.calls] == ["aa", "bb"]
    assert len(rescored) == 2 and all(d == "deps" for d, _ in rescored)  # no-LLM rebuild per label
    session.expire_all()
    assert session.scalar(select(Ingredient.short_label).where(Ingredient.canonical_name == "salt")) == "seasoning"


def test_backfill_labels_uses_the_cheap_model_and_the_real_budget(session, monkeypatch):
    from ingredientsbuddy import cli
    from ingredientsbuddy.budget import Budget
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setattr(cli, "FastEmbedder", lambda: None)
    kb = cli._label_knowledge_base(session, get_settings())
    assert kb.llm.model_id == get_settings().haiku_model_id
    assert isinstance(kb.budget, Budget)


def test_backfill_labels_limit_must_be_positive(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    result = CliRunner().invoke(app, ["backfill-labels", "--limit", "0"])
    assert result.exit_code == 2


def test_backfill_labels_without_api_key_exits_cleanly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = CliRunner().invoke(app, ["backfill-labels"])
    assert result.exit_code == 1 and "ANTHROPIC_API_KEY is not set" in result.output
