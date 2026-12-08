from typer.testing import CliRunner

from ingredientsbuddy.cli import app
from ingredientsbuddy.scan import result_version


KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")


def _no_keys(monkeypatch):
    for var in KEYS:
        monkeypatch.delenv(var, raising=False)


def test_research_without_api_key_exits_cleanly(monkeypatch):
    _no_keys(monkeypatch)
    result = CliRunner().invoke(app, ["research", "maltodextrin"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in result.output  # the research model is claude-haiku-5-5
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_production_commands_need_only_the_research_model_key(monkeypatch):
    _no_keys(monkeypatch)
    for args in (["retry-pending"], ["backfill-labels"], ["research", "x"]):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1, args
        assert "ANTHROPIC_API_KEY is not set; export it and try again." in result.output
        assert "OPENAI" not in result.output


def test_seed_commands_need_both_keys(monkeypatch):
    _no_keys(monkeypatch)
    for args in (["seed-estimate"], ["seed", "--max-usd", "1"]):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1, args
        assert "ANTHROPIC_API_KEY and OPENAI_API_KEY are not set; export them and try again." in result.output
    for present, missing in (("OPENAI_API_KEY", "ANTHROPIC_API_KEY"), ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")):
        _no_keys(monkeypatch)
        monkeypatch.setenv(present, "test-key-not-used")
        result = CliRunner().invoke(app, ["seed", "--max-usd", "1"])
        assert result.exit_code == 1 and f"{missing} is not set" in result.output


def test_seed_batch_is_gone():
    from ingredientsbuddy import cli, seeding

    result = CliRunner().invoke(app, ["seed-batch", "submit", "--max-usd", "1"])
    assert result.exit_code == 2 and "No such command" in result.output
    assert "seed-batch" not in CliRunner().invoke(app, ["--help"]).output
    for gone in ("submit_batch", "collect_batch", "BATCH_PRICE_FACTOR"):
        assert not hasattr(seeding, gone)
    assert not hasattr(cli, "anthropic")


def test_seed_uses_haiku_and_luna_together(monkeypatch):
    from ingredientsbuddy import cli
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.llm import ClaudeIngredientLLM
    from ingredientsbuddy.llm_openai import OpenAIIngredientLLM
    from ingredientsbuddy.research import DualResearchLLM
    from ingredientsbuddy.seeding import SeedReport

    for var in KEYS:
        monkeypatch.setenv(var, "test-key-not-used")
    dual = cli._seed_llm(get_settings())
    assert isinstance(dual, DualResearchLLM)
    assert isinstance(dual.primary, ClaudeIngredientLLM) and dual.primary.model_id == "claude-haiku-5-5"
    assert isinstance(dual.second, OpenAIIngredientLLM) and dual.second.model == "gpt-6-luna"
    assert dual.second.effort == "medium"

    seen = {}
    monkeypatch.setattr(cli, "load_seed_names", lambda p: ["a"])
    monkeypatch.setattr(cli, "_knowledge_base", lambda session, settings, llm=None: seen.setdefault("llm", llm))

    def fake_run(kb, names, max_usd, concurrency):
        return SeedReport(researched=1, spent_usd=0.0006)

    monkeypatch.setattr(cli, "run_direct", fake_run)
    result = CliRunner().invoke(app, ["seed", "--max-usd", "1"])
    assert result.exit_code == 0, result.output
    assert isinstance(seen["llm"], DualResearchLLM)


def test_seed_estimate_notice_reflects_both_models(monkeypatch):
    from ingredientsbuddy import cli, seeding
    from ingredientsbuddy.seeding import Estimate

    assert seeding.APPROX_USD_PER_NAME == 0.0006
    for var in KEYS:
        monkeypatch.setenv(var, "test-key-not-used")
    monkeypatch.setattr(cli, "load_seed_names", lambda p: ["a", "b"])
    monkeypatch.setattr(cli, "_knowledge_base", lambda session, settings, llm=None: None)
    monkeypatch.setattr(cli, "estimate", lambda kb, names, sample: Estimate(25, 0.0006, 100, 0.06, True))
    result = CliRunner().invoke(app, ["seed-estimate"])
    assert result.exit_code == 0, result.output
    assert "Researching 25 names with both seeding models" in result.output and "~$0.015" in result.output
    assert "projected cost: $0.06" in result.output and "batch" not in result.output


def test_production_construction_sites_use_haiku(session, monkeypatch):
    from fakes import make_draft

    from ingredientsbuddy import cli
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.llm import ClaudeIngredientLLM, Usage

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setattr(cli, "FastEmbedder", lambda: None)
    for kb in (cli._knowledge_base(session, get_settings()), cli._label_knowledge_base(session, get_settings())):
        assert isinstance(kb.llm.inner, ClaudeIngredientLLM) and kb.llm.model_id == "claude-haiku-5-5"
        assert kb.llm.mode == "shadow"  # production research is checked (research.CheckedResearchLLM)

    asked = []

    class _Fake:
        def research(self, name):
            return make_draft(name), Usage("claude-haiku-5-5", 10, 10)

    import ingredientsbuddy.research as research

    monkeypatch.setattr(research, "make_research_llm", lambda settings, model, **kw: asked.append(model) or _Fake())
    monkeypatch.setattr(cli, "verify_references", lambda refs, http: [])
    result = CliRunner().invoke(app, ["research", "salt"])
    assert result.exit_code == 0, result.output
    assert asked == ["claude-haiku-5-5"]


GOLD_RECORD = {
    "name": "Whey",
    "group": "dairy",
    "draft": {
        "canonical_name": "whey", "short_label": "milk protein", "aliases": ["sweet whey"], "step": 2,
        "step_reason": "r", "default_role": "functional", "source_materials": ["milk"], "allergens": ["milk"],
        "source_unclear": False, "description": "d", "references": [],
    },
    "gold": {
        "required_allergens": ["milk"], "optional_allergens": [], "step": 2, "acceptable_steps": [2],
        "role": "functional", "source_unclear": False, "confidence": "high", "notes": "",
    },
}


def test_import_gold_command(session, monkeypatch, tmp_path):
    import json

    from fakes import FakeEmbedder

    from ingredientsbuddy import cli

    _no_keys(monkeypatch)  # no AI calls, so no key is needed
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps(GOLD_RECORD) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "FastEmbedder", FakeEmbedder)
    result = CliRunner().invoke(app, ["import-gold", "--path", str(path)])
    assert result.exit_code == 0, result.output
    assert "stored 1 gold ingredient(s)" in result.output
    again = CliRunner().invoke(app, ["import-gold", "--path", str(path)])
    assert "stored 0 gold ingredient(s)" in again.output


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
    assert session.get(Product, BREAD).rules_version == result_version(deps.rules)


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


def test_backfill_labels_uses_the_research_model_and_the_real_budget(session, monkeypatch):
    from ingredientsbuddy import cli
    from ingredientsbuddy.budget import Budget
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setattr(cli, "FastEmbedder", lambda: None)
    kb = cli._label_knowledge_base(session, get_settings())
    assert kb.llm.model_id == get_settings().research_model == "claude-haiku-5-5"
    assert isinstance(kb.budget, Budget)


def test_backfill_labels_limit_must_be_positive(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    result = CliRunner().invoke(app, ["backfill-labels", "--limit", "0"])
    assert result.exit_code == 2


def test_backfill_labels_without_api_key_exits_cleanly(monkeypatch):
    _no_keys(monkeypatch)
    result = CliRunner().invoke(app, ["backfill-labels"])
    assert result.exit_code == 1 and "ANTHROPIC_API_KEY is not set" in result.output


def _fdc_food(gtin: str, ingredients: str) -> dict:
    return {
        "gtinUpc": gtin,
        "description": "Thing",
        "ingredients": ingredients,
        "publishedDate": "2024-01-01",
        "foodNutrients": [],
    }


def test_fdc_coverage_counts(session, monkeypatch):
    import httpx
    import respx
    from sqlalchemy import func, select

    from ingredientsbuddy.fdc import FDC_SEARCH_URL
    from ingredientsbuddy.models import WantedBarcode

    session.add_all(
        [
            WantedBarcode(barcode="0012345678905", reason="not_found", times_requested=5),
            WantedBarcode(barcode="0099999999999", reason="no_ingredients", times_requested=1),
        ]
    )
    session.commit()
    monkeypatch.setenv("IB_FDC_API_KEY", "test-key")
    with respx.mock(assert_all_called=False) as router:
        router.get(FDC_SEARCH_URL).mock(
            return_value=httpx.Response(
                200, json={"foods": [_fdc_food("012345678905", "FLOUR, WATER")]}
            )
        )
        result = CliRunner().invoke(app, ["fdc-coverage"])
    assert result.exit_code == 0, result.output
    assert "checked 2, found in USDA 1 (with ingredients 1)" in result.output
    assert session.scalar(select(func.count()).select_from(WantedBarcode)) == 2


def test_fdc_coverage_needs_key():
    result = CliRunner().invoke(app, ["fdc-coverage"])
    assert result.exit_code == 1
    assert "IB_FDC_API_KEY is not set" in result.output


def test_fdc_coverage_stops_when_usda_fails(session, monkeypatch):
    import httpx
    import respx

    from ingredientsbuddy.fdc import FDC_SEARCH_URL
    from ingredientsbuddy.models import WantedBarcode

    session.add_all(
        [
            WantedBarcode(barcode="0012345678905", reason="not_found", times_requested=5),
            WantedBarcode(barcode="0099999999999", reason="not_found", times_requested=1),
        ]
    )
    session.commit()
    monkeypatch.setenv("IB_FDC_API_KEY", "test-key")
    with respx.mock(assert_all_called=False) as router:
        router.get(FDC_SEARCH_URL).mock(return_value=httpx.Response(429, json={}))
        result = CliRunner().invoke(app, ["fdc-coverage"])
    assert result.exit_code == 1
    assert "USDA unavailable or rate-limited after 0 barcode(s)" in result.output


def test_eval_command_refuses_without_yes(monkeypatch, tmp_path):
    """eval-origin-gold prints the worst-case cost, then refuses to spend without --yes: no client, no check."""
    import json

    from ingredientsbuddy import cli

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    calls = []
    monkeypatch.setattr(cli, "make_check_client", lambda settings: calls.append("client"))
    monkeypatch.setattr(cli, "run_origin_check", lambda *a: calls.append("check"))
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({
        "barcode": "111", "name": "Snack", "brand": "Brandx", "ingredients_text": "oats",
        "subjects": [{"ingredient_id": 0, "label_name": "", "expected": [{"kind": "made", "place_key": "it"}]}],
    }) + "\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["eval-origin-gold", str(gold)])
    assert result.exit_code != 0
    assert "worst case $" in result.output and "--yes" in result.output
    assert calls == []
