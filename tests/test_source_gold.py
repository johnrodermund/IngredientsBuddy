"""Gold-set tooling for ingredient source web checks: drafting candidates from our own products,
grading outcomes against the owner's answers, and the `ib source-gold` commands (fakes only: no
real model or network call)."""

import json
import re
from datetime import UTC, datetime

import pytest
from test_source_checks import STARCHES, deps, iid, make  # noqa: F401  (deps is a fixture)
from typer.testing import CliRunner

from ingredientsbuddy import cli
from ingredientsbuddy.allergen_check import CheckFailed
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Product
from ingredientsbuddy.source_check import OpenIngredient, SourceClaim, SourceOutcome
from ingredientsbuddy.source_gold import draft_candidates, grade, load_gold, worst_case_usd


def outcome(claims, cost=0.05):
    return SourceOutcome(claims, "summary", "claude-haiku-5-5", 2, cost)


def claim(ingredient_id, source, url="https://maker.example/a"):
    return SourceClaim(ingredient_id, source, f"made from {source}", url, "Maker")


def ing(ingredient_id, name, expected, materials=("corn", "wheat")):
    return {"ingredient_id": ingredient_id, "ingredient": name, "label_name": name,
            "source_materials": list(materials), "expected": expected}


GOLD = [
    {"barcode": "111", "name": "A", "brand": "Bx", "ingredients_text": "maltodextrin, sugar", "kind": "open",
     "ingredients": [ing(1, "maltodextrin", ["corn"]), ing(2, "sugar", ["cane"], ("cane", "beet"))]},
    {"barcode": "222", "name": "B", "brand": "Bx", "ingredients_text": "dextrose, modified starch", "kind": "open",
     "ingredients": [ing(3, "dextrose", []), ing(4, "modified starch", ["potato", "tapioca"], STARCHES)]},
    {"barcode": "333", "name": "C", "brand": "Bx", "ingredients_text": "maltodextrin (corn)", "kind": "label",
     "ingredients": [ing(1, "maltodextrin", ["corn"])]},
]


# -- grade --------------------------------------------------------------------------------------


def test_grade_counts_correct_wrong_missed_and_false_found():
    outcomes = {
        "111": outcome([
            claim(1, "corn", "https://maker.example/1"),
            claim(1, "corn", "https://shop.example/1"),  # a second page for the same source: counted once
            claim(2, "beet"),
        ], cost=0.05),
        "222": outcome([claim(3, "corn"), claim(4, "potato")], cost=0.07),
    }
    report = grade(GOLD, outcomes)
    assert report["correct"] == 2  # maltodextrin corn, modified starch potato
    assert report["wrong_source"] == 1  # sugar beet (the owner said cane)
    assert report["missed"] == 2  # sugar cane, modified starch tapioca
    assert report["false_found"] == 1  # dextrose: nobody states it, the check claimed corn
    assert report["checks"] == 2
    assert report["not_run"] == ["333"]
    assert report["cost_usd"] == pytest.approx(0.12)
    assert report["cost_per_check"] == pytest.approx(0.06)
    assert report["wrong"] == [
        {"barcode": "111", "ingredient": "sugar", "source_material": "beet", "expected": ["cane"],
         "urls": ["https://maker.example/a"]},
    ]
    assert report["false"] == [
        {"barcode": "222", "ingredient": "dextrose", "source_material": "corn", "expected": [],
         "urls": ["https://maker.example/a"]},
    ]


def test_grade_nothing_found_on_a_nobody_states_it_ingredient_is_no_error():
    report = grade(GOLD[1:2], {"222": outcome([], cost=0.03)})
    assert (report["correct"], report["wrong_source"], report["false_found"]) == (0, 0, 0)
    assert report["missed"] == 2  # potato and tapioca
    assert report["cost_per_check"] == pytest.approx(0.03)


def test_grade_ignores_claims_for_ingredients_outside_the_gold_record():
    report = grade(GOLD[2:], {"333": outcome([claim(1, "corn"), claim(99, "wheat")])})
    assert (report["correct"], report["wrong_source"], report["false_found"], report["missed"]) == (1, 0, 0, 0)


def test_grade_with_no_checks_run():
    report = grade(GOLD, {})
    assert report["checks"] == 0 and report["cost_per_check"] == 0.0 and report["not_run"] == ["111", "222", "333"]


def test_grade_refuses_an_unfilled_expected():
    gold = [dict(GOLD[0], ingredients=[ing(1, "maltodextrin", None)])]
    with pytest.raises(ValueError, match="111.*maltodextrin"):
        grade(gold, {})


def test_load_gold_reads_jsonl_and_refuses_unfilled(tmp_path):
    path = tmp_path / "gold.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in GOLD) + "\n", encoding="utf-8")
    assert load_gold(path) == GOLD
    path.write_text(json.dumps(dict(GOLD[0], ingredients=[ing(1, "maltodextrin", None)])) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected"):
        load_gold(path)


def test_worst_case_cost_grows_with_checks_and_needs_a_price():
    settings = get_settings()
    one = worst_case_usd(settings, "claude-haiku-5-5", 1)
    assert one > settings.source_check_max_searches * 0.01  # at least the search fees
    assert worst_case_usd(settings, "claude-haiku-5-5", 30) == pytest.approx(30 * one)
    assert worst_case_usd(settings, "claude-sonnet-5-5", 1) > one
    with pytest.raises(KeyError):
        worst_case_usd(settings, "claude-unknown", 1)


# -- draft_candidates -----------------------------------------------------------------------------

LABELS = {
    "0000000000101": "maltodextrin (corn), sugar, salt",  # label states maltodextrin's source
    "0000000000102": "sugar (cane), salt",
    "0000000000201": "maltodextrin, sugar, salt",  # open only
    "0000000000202": "modified starch, salt",
    "0000000000203": "sugar, salt",
    "0000000000301": "salt",  # nothing eligible
}


@pytest.fixture
def products(session, deps):  # noqa: F811
    for code, text in LABELS.items():
        make(session, deps, code=code, text=text)
    shopper, _ = make(session, deps, code="0000000000401", text="maltodextrin (corn), sugar")
    shopper.source = "user"  # an unreviewed shopper submission: never drafted
    session.add(Product(barcode="0000000000501", name="No result", ingredients_text="maltodextrin"))
    session.commit()
    return session


def test_draft_takes_about_a_third_label_products_and_the_rest_open(products):
    rows = draft_candidates(products, n=3)
    assert [(r["barcode"], r["kind"]) for r in rows] == [
        ("0000000000101", "label"), ("0000000000201", "open"), ("0000000000202", "open"),
    ]
    label, open_ = rows[0], rows[1]
    assert label["name"] == "Snack" and label["brand"] == "Brandx"
    assert label["ingredients_text"] == LABELS["0000000000101"]
    assert label["ingredients"] == [{
        "ingredient_id": iid(products, "maltodextrin"), "ingredient": "maltodextrin", "label_name": "maltodextrin",
        "source_materials": STARCHES, "label_states": ["corn"], "expected": None,
    }]
    assert open_["ingredients"] == [
        {"ingredient_id": iid(products, "maltodextrin"), "ingredient": "maltodextrin", "label_name": "maltodextrin",
         "source_materials": STARCHES, "label_states": [], "expected": None},
        {"ingredient_id": iid(products, "sugar"), "ingredient": "sugar", "label_name": "sugar",
         "source_materials": ["cane", "beet"], "label_states": [], "expected": None},
    ]


def test_draft_fills_from_the_other_kind_when_one_runs_short(products):
    rows = draft_candidates(products, n=30)
    assert [(r["barcode"], r["kind"]) for r in rows] == [
        ("0000000000101", "label"), ("0000000000102", "label"),
        ("0000000000201", "open"), ("0000000000202", "open"), ("0000000000203", "open"),
    ]
    rows = draft_candidates(products, n=4)  # 1 label wanted, 3 open: exactly enough
    assert [r["kind"] for r in rows] == ["label", "open", "open", "open"]
    rows = draft_candidates(products, n=6)  # 2 label, 4 open wanted; only 3 open: a label fills in
    assert [r["kind"] for r in rows] == ["label", "label", "open", "open", "open"]


def test_draft_prefers_recently_scanned_products(products):
    products.get(Product, "0000000000203").last_scanned_at = datetime(2026, 12, 7, tzinfo=UTC)
    products.commit()
    rows = draft_candidates(products, n=3)
    assert [r["barcode"] for r in rows] == ["0000000000101", "0000000000203", "0000000000201"]


# -- ib source-gold ------------------------------------------------------------------------------


def _db(monkeypatch, session):
    monkeypatch.setenv("IB_DATABASE_URL", session.get_bind().url.render_as_string(False))


def test_cli_draft_writes_candidates_and_never_overwrites(products, tmp_path, monkeypatch):
    _db(monkeypatch, products)
    out = tmp_path / "gold-sources" / "candidates.jsonl"
    result = CliRunner().invoke(cli.app, ["source-gold", "draft", "--n", "3", "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in rows] == ["label", "open", "open"]
    assert "wrote 3 candidate(s)" in result.output
    out.write_text("owner edits\n", encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["source-gold", "draft", "--out", str(out)])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert out.read_text(encoding="utf-8") == "owner edits\n"


def _gold_file(tmp_path, records=GOLD):
    path = tmp_path / "gold.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


class FakeRun:
    """Stands in for run_source_check: records what it was asked and answers from a table."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, client, settings, facts, scope):
        self.calls.append((client, settings.source_check_model, facts, scope))
        answer = self.answers[facts.barcode]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def fake_eval(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    client = object()
    monkeypatch.setattr(cli, "make_check_client", lambda settings: client)
    run = FakeRun({
        "111": outcome([claim(1, "corn"), claim(2, "beet")], cost=0.05),
        "222": CheckFailed("source check failed: APIError", 0.02, 1),
        "333": outcome([claim(1, "corn")], cost=0.04),
    })
    monkeypatch.setattr(cli, "run_source_check", run)
    return client, run


def test_cli_eval_runs_every_gold_product_with_the_chosen_model(fake_eval, tmp_path):
    client, run = fake_eval
    out = tmp_path / "report.json"
    result = CliRunner().invoke(cli.app, [
        "source-gold", "eval", "--model", "claude-sonnet-5-5", "--gold", str(_gold_file(tmp_path)), "--out", str(out),
    ])
    assert result.exit_code == 0, result.output
    worst = worst_case_usd(get_settings(), "claude-sonnet-5-5", 3)
    assert f"worst case ${worst:.2f}" in result.output
    assert [(c[0], c[1], c[2].barcode) for c in run.calls] == [
        (client, "claude-sonnet-5-5", "111"), (client, "claude-sonnet-5-5", "222"), (client, "claude-sonnet-5-5", "333"),
    ]
    _, _, facts, scope = run.calls[0]
    assert (facts.name, facts.brand, facts.ingredients_text) == ("A", "Bx", "maltodextrin, sugar")
    assert scope == [OpenIngredient(1, "maltodextrin", ("corn", "wheat")), OpenIngredient(2, "sugar", ("cane", "beet"))]
    assert "correct 2, wrong source 1, missed 1, false found 0" in result.output
    assert "failed 1: 222 (source check failed: APIError)" in result.output
    assert "cost $0.11" in result.output  # 0.05 + 0.04, plus 0.02 spent by the failed check
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model"] == "claude-sonnet-5-5" and report["failed"] == {"222": "source check failed: APIError"}
    assert report["cost_usd"] == pytest.approx(0.11)


def test_cli_eval_needs_an_existing_gold_path(fake_eval, tmp_path):
    _, run = fake_eval
    result = CliRunner().invoke(cli.app, ["source-gold", "eval", "--model", "claude-haiku-5-5"])
    assert result.exit_code != 0 and "--gold" in result.output
    result = CliRunner().invoke(cli.app, [
        "source-gold", "eval", "--model", "claude-haiku-5-5", "--gold", str(tmp_path / "missing.jsonl"),
    ])
    assert result.exit_code != 0
    assert run.calls == []


def test_cli_eval_refuses_unfilled_gold_unpriced_model_and_missing_key(fake_eval, tmp_path, monkeypatch):
    _, run = fake_eval
    unfilled = _gold_file(tmp_path, [dict(GOLD[0], ingredients=[ing(1, "maltodextrin", None)])])
    result = CliRunner().invoke(cli.app, ["source-gold", "eval", "--model", "claude-haiku-5-5", "--gold", str(unfilled)])
    assert result.exit_code == 1 and "expected" in result.output
    gold = _gold_file(tmp_path)
    for model in ("claude-unknown", "gpt-6-luna"):
        result = CliRunner().invoke(cli.app, ["source-gold", "eval", "--model", model, "--gold", str(gold)])
        assert result.exit_code == 1, model
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = CliRunner().invoke(cli.app, ["source-gold", "eval", "--model", "claude-haiku-5-5", "--gold", str(gold)])
    assert result.exit_code == 1 and "ANTHROPIC_API_KEY is not set" in result.output
    assert run.calls == []


# -- the gold file is checked whole before anything is spent (final review) ---------------------


def _without(d, key):
    return {k: v for k, v in d.items() if k != key}


def _with_ingredient(record, **changes):
    return dict(record, ingredients=[dict(record["ingredients"][0], **changes), *record["ingredients"][1:]])


# Each bad gold file (as records; [] is an empty file), and what the error must say.
BAD_GOLD = {
    "missing_ingredient_id": ([dict(GOLD[0], ingredients=[_without(GOLD[0]["ingredients"][0], "ingredient_id")])],
                              r"line 1 \(barcode 111\).*missing ingredient_id"),
    "missing_ingredient_key": ([dict(GOLD[0], ingredients=[_without(GOLD[0]["ingredients"][0], "source_materials")])],
                               r"line 1 \(barcode 111\).*maltodextrin.*missing source_materials"),
    "missing_label_name": ([GOLD[0], dict(GOLD[1], ingredients=[_without(GOLD[1]["ingredients"][0], "label_name")])],
                           r"line 2 \(barcode 222\).*dextrose.*missing label_name"),
    "missing_barcode": ([_without(GOLD[0], "barcode")], r"line 1\b.*missing barcode"),
    "missing_ingredients": ([_without(GOLD[0], "ingredients")], r"line 1 \(barcode 111\).*missing ingredients"),
    "expected_typo": ([_with_ingredient(GOLD[0], expected=["Corn"])],
                      r"line 1 \(barcode 111\).*maltodextrin.*Corn.*source_materials"),
    "expected_duplicate": ([_with_ingredient(GOLD[0], expected=["corn", "corn"])],
                           r"line 1 \(barcode 111\).*maltodextrin.*twice"),
    "expected_unfilled": ([_with_ingredient(GOLD[0], expected=None)], r"line 1 \(barcode 111\).*maltodextrin.*expected"),
    "duplicate_barcode": ([GOLD[0], GOLD[1], GOLD[0]], r"line 3 \(barcode 111\).*duplicate barcode"),
    "empty_file": ([], r"no products"),
}


@pytest.mark.parametrize("case", sorted(BAD_GOLD))
def test_load_gold_refuses_a_bad_file_naming_line_and_problem(tmp_path, case):
    records, message = BAD_GOLD[case]
    with pytest.raises(ValueError, match=message):
        load_gold(_gold_file(tmp_path, records))


@pytest.mark.parametrize("case", sorted(BAD_GOLD))
def test_cli_eval_refuses_a_bad_gold_file_before_key_client_or_check(fake_eval, tmp_path, monkeypatch, case):
    """Refused before the API key check (no key set here, yet the gold error is what it says), before a
    client is built and before any check runs."""
    _, run = fake_eval
    built = []
    monkeypatch.setattr(cli, "make_check_client", lambda settings: built.append(settings))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    records, message = BAD_GOLD[case]
    result = CliRunner().invoke(cli.app, [
        "source-gold", "eval", "--model", "claude-haiku-5-5", "--gold", str(_gold_file(tmp_path, records)),
    ])
    assert result.exit_code == 1, result.output
    assert "refusing to run" in result.output and "ANTHROPIC_API_KEY" not in result.output
    assert re.search(message, result.output.replace("\n", " ")), result.output
    assert run.calls == [] and built == []
