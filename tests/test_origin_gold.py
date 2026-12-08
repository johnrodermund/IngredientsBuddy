"""Gold-set tooling for the origin web check: drafting candidates from our own products, reading the
owner's answers, grading outcomes by country, and the `ib draft-origin-gold` / `ib eval-origin-gold`
commands (fakes only: no real model or network call)."""

import json
import re

import pytest
from test_origin_checks import deps, iid, make  # noqa: F401  (deps is a fixture)
from typer.testing import CliRunner

from ingredientsbuddy import cli
from ingredientsbuddy.allergen_check import CheckFailed
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Product
from ingredientsbuddy.origin_check import OriginClaim, OriginOutcome, Subject
from ingredientsbuddy.origin_gold import draft_candidates, grade, load_gold, run_gold, worst_case_usd
from ingredientsbuddy.source_gold import worst_case_usd as source_worst_case_usd

URL = "https://brandx.example/faq"


def outcome(*claims, cost=0.04):
    return OriginOutcome(list(claims), "summary", "claude-haiku-5-5", 2, cost)


def made(place_text, place_key, url=URL):
    return OriginClaim(None, "made", place_text, place_key, f"Made in {place_text}.", url, "Brandx")


def grown(ingredient_id, place_text, place_key, url=URL):
    return OriginClaim(ingredient_id, "grown", place_text, place_key, f"Grown in {place_text}.", url, "Brandx")


def subject(ingredient_id, label_name, *expected):
    """expected: (kind, place_key) pairs, or a single None for "not answered yet"."""
    if expected == (None,):
        return {"ingredient_id": ingredient_id, "label_name": label_name, "expected": None}
    return {"ingredient_id": ingredient_id, "label_name": label_name,
            "expected": [{"kind": k, "place_key": p} for k, p in expected]}


def record(barcode, *subjects):
    return {"barcode": barcode, "name": "Snack", "brand": "Brandx", "ingredients_text": "oats, sugar, cocoa",
            "subjects": list(subjects)}


# Every subject answered: the product is made in Italy, oats are grown in Canada, sugar nobody states,
# cocoa comes from Colombia.
FULL = record(
    "111",
    subject(0, "", ("made", "it")),
    subject(1, "oats", ("grown", "ca")),
    subject(2, "sugar"),
    subject(3, "cocoa", ("grown", "co")),
)


def _gold_file(tmp_path, records, extra_lines=()):
    path = tmp_path / "gold.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + "".join(extra_lines), encoding="utf-8")
    return path


# -- draft_candidates -----------------------------------------------------------------------------


def test_draft_has_null_expected_and_product_subject_first(session, deps):  # noqa: F811
    make(session, deps, code="0000000000101", text="oats, sugar, water, cocoa, salt")
    make(session, deps, code="0000000000102", text="water, salt")  # only the product to ask about
    shopper = make(session, deps, code="0000000000103", text="oats")
    shopper.source = "user"  # an unreviewed shopper submission: never drafted
    session.add(Product(barcode="0000000000104", name="No result", ingredients_text="oats"))
    session.commit()
    rows = draft_candidates(session)
    assert [r["barcode"] for r in rows] == ["0000000000101", "0000000000102"]
    first = rows[0]
    assert (first["name"], first["brand"], first["ingredients_text"]) == (
        "Snack", "Brandx", "oats, sugar, water, cocoa, salt")
    assert first["subjects"] == [
        {"ingredient_id": 0, "label_name": "", "expected": None},
        {"ingredient_id": iid(session, "oats"), "label_name": "oats", "expected": None},
        {"ingredient_id": iid(session, "sugar"), "label_name": "sugar", "expected": None},
        {"ingredient_id": iid(session, "cocoa"), "label_name": "cocoa", "expected": None},
    ]
    assert rows[1]["subjects"] == [{"ingredient_id": 0, "label_name": "", "expected": None}]
    assert [r["barcode"] for r in draft_candidates(session, limit=1)] == ["0000000000101"]


# -- load_gold --------------------------------------------------------------------------------------


def test_load_skips_unanswered_and_rejects_unknown_place_key(tmp_path):
    partly = record("222", subject(0, "", ("made", "us")), subject(1, "oats", None))
    assert load_gold(_gold_file(tmp_path, [FULL, partly], ["\n"])) == [FULL]
    unknown = record("333", subject(0, "", ("made", "atlantis")))
    with pytest.raises(ValueError, match=r"line 2 \(barcode 333\).*atlantis"):
        load_gold(_gold_file(tmp_path, [FULL, unknown]))
    with pytest.raises(ValueError, match=r"line 2\b.*not valid JSON"):
        load_gold(_gold_file(tmp_path, [FULL], ["{not json\n"]))


BAD_GOLD = {
    "missing_subjects": ({"barcode": "444"}, r"line 1 \(barcode 444\).*missing name, brand, ingredients_text, subjects"),
    "no_barcode": ({"subjects": [subject(0, "", ("made", "us"))]}, r"line 1\b.*missing barcode"),
    "product_not_first": (record("444", subject(1, "oats", ("grown", "ca")), subject(0, "", ("made", "us"))),
                          r"line 1 \(barcode 444\).*product"),
    "product_grown": (record("444", subject(0, "", ("grown", "us"))), r"line 1 \(barcode 444\).*made"),
    "bad_kind": (record("444", subject(0, "", ("made", "us")), subject(1, "oats", ("farmed", "ca"))),
                 r"line 1 \(barcode 444\).*oats.*kind"),
    "no_country": (record("444", subject(0, "", ("made", "us")), subject(1, "oats", ("grown", "region:europe"))),
                   r"line 1 \(barcode 444\).*oats.*region:europe"),
    "same_place_twice": (record("444", subject(0, "", ("made", "us-mn"), ("made", "us-mn"))),
                         r"line 1 \(barcode 444\).*us-mn.*twice"),
    "no_name": ({k: v for k, v in record("444", subject(0, "", ("made", "us"))).items() if k != "name"},
                r"line 1 \(barcode 444\).*missing name"),
    "no_brand_or_text": ({k: v for k, v in record("444", subject(0, "", ("made", "us"))).items()
                          if k not in ("brand", "ingredients_text")},
                         r"line 1 \(barcode 444\).*missing brand, ingredients_text"),
    "name_not_text": (dict(record("444", subject(0, "", ("made", "us"))), name=7),
                      r"line 1 \(barcode 444\).*name"),
    "duplicate_subject": (record("444", subject(0, "", ("made", "us")), subject(1, "oats"), subject(1, "oats")),
                          r"line 1 \(barcode 444\).*oats.*twice"),
}


@pytest.mark.parametrize("case", sorted(BAD_GOLD))
def test_load_gold_refuses_a_bad_record_naming_line_and_problem(tmp_path, case):
    bad, message = BAD_GOLD[case]
    with pytest.raises(ValueError, match=message):
        load_gold(_gold_file(tmp_path, [bad]))


def test_load_gold_refuses_duplicates_and_a_file_with_nothing_answered(tmp_path):
    with pytest.raises(ValueError, match=r"line 2 \(barcode 111\).*duplicate barcode"):
        load_gold(_gold_file(tmp_path, [FULL, FULL]))
    with pytest.raises(ValueError, match="no answered records"):
        load_gold(_gold_file(tmp_path, [record("222", subject(0, "", None))]))


def test_load_gold_accepts_several_places_in_one_country(tmp_path):
    two_states = record("666", subject(0, "", ("made", "us")), subject(1, "oats", ("grown", "us-mn"), ("grown", "us-wi")))
    assert load_gold(_gold_file(tmp_path, [two_states])) == [two_states]


def test_load_gold_keeps_the_owners_link_on_an_answer(tmp_path):
    linked = record("555", {"ingredient_id": 0, "label_name": "",
                            "expected": [{"kind": "made", "place_key": "it", "url": "https://maker.example/about"}]})
    assert load_gold(_gold_file(tmp_path, [linked])) == [linked]


# -- grade ------------------------------------------------------------------------------------------


def test_grade_correct_wrong_found_on_none_missed():
    result = grade(FULL, outcome(
        made("Italy", "it"),  # correct
        made("Parma, Italy", "it", url="https://shop.example"),  # the same country again: counted once
        grown(1, "France", "fr"),  # wrong: the owner says Canada
        grown(2, "Brazil", "br"),  # found on none: nobody states where the sugar comes from
        grown(99, "Peru", "pe"),  # not a subject of this record: ignored
    ))
    # cocoa (Colombia) and oats (Canada) were not claimed
    assert result == {"correct": 1, "wrong": 1, "same_country": 0, "found_on_none": 1, "missed": 2}


def counts(correct=0, wrong=0, same_country=0, found_on_none=0, missed=0):
    return {"correct": correct, "wrong": wrong, "same_country": same_country, "found_on_none": found_on_none,
            "missed": missed}


def test_grade_exact_key_is_correct():
    gold = record("111", subject(0, "", ("made", "us-mn")))
    assert grade(gold, outcome(made("Minnesota", "us-mn"))) == counts(correct=1)


def test_grade_other_state_of_the_answers_country_is_same_country_not_correct():
    gold = record("111", subject(0, "", ("made", "us-mn")))
    assert grade(gold, outcome(made("Texas", "us-tx"))) == counts(same_country=1, missed=1)


def test_grade_state_claim_against_a_country_answer_is_same_country():
    gold = record("111", subject(0, "", ("made", "us")))
    assert grade(gold, outcome(made("Minnesota", "us-mn"))) == counts(same_country=1, missed=1)


def test_grade_country_claim_against_a_state_answer_is_same_country():
    gold = record("111", subject(0, "", ("made", "us-mn")))
    assert grade(gold, outcome(made("USA", "us"))) == counts(same_country=1, missed=1)


def test_grade_georgia_the_country_against_the_us_state_is_a_wrong_place():
    gold = record("111", subject(0, "", ("made", "ge")))
    assert grade(gold, outcome(made("Georgia", "us-ga"))) == counts(wrong=1, missed=1)


def test_grade_two_states_claimed_for_one_subject_both_count():
    gold = record("111", subject(0, "", ("made", "us-mn")))
    report = run_gold([gold], lambda facts, scope: outcome(made("Minnesota", "us-mn"), made("Texas", "us-tx")))
    assert grade(gold, outcome(made("Minnesota", "us-mn"), made("Texas", "us-tx"))) == counts(correct=1, same_country=1)
    assert [r["claimed"] for r in report["correct_claims"]] == ["Minnesota"]
    assert [r["claimed"] for r in report["same_country_claims"]] == ["Texas"]


def test_grade_answer_with_two_states_grades_each():
    gold = record("111", subject(0, "", ("made", "us")), subject(1, "oats", ("grown", "us-mn"), ("grown", "us-wi")))
    assert grade(gold, outcome(grown(1, "Minnesota", "us-mn"))) == counts(correct=1, missed=2)  # us-wi, us
    assert grade(gold, outcome(grown(1, "Minnesota", "us-mn"), grown(1, "Wisconsin", "us-wi"))) == counts(
        correct=2, missed=1)


def test_grade_claim_without_place_key_or_of_another_kind_matches_nothing():
    gold = record("111", subject(0, "", ("made", "us")), subject(1, "oats", ("grown", "ca")))
    result = grade(gold, outcome(
        made("the Pacific Northwest", None),
        OriginClaim(1, "made", "Canada", "ca", "Milled in Canada.", URL, "Brandx"),
    ))
    assert result == counts(wrong=2, missed=2)


# -- run_gold ---------------------------------------------------------------------------------------


def test_run_gold_totals_with_fake_check():
    other = record("222", subject(0, "", ("made", "us")), subject(1, "oats"))
    failing = record("333", subject(0, "", ("made", "mx")))
    calls = []

    def check(facts, scope):
        calls.append((facts, scope))
        if facts.barcode == "333":
            raise CheckFailed("origin check failed: APIError", 0.02, 1)
        if facts.barcode == "111":
            return outcome(made("Italy", "it"), grown(1, "France", "fr"), cost=0.05)
        return outcome(made("Minnesota", "us-mn"), grown(1, "Canada", "ca"), cost=0.03)

    report = run_gold([FULL, other, failing], check)
    facts, scope = calls[0]
    assert (facts.barcode, facts.name, facts.brand, facts.ingredients_text) == ("111", "Snack", "Brandx", "oats, sugar, cocoa")
    assert scope == [Subject(0, ""), Subject(1, "oats"), Subject(2, "sugar"), Subject(3, "cocoa")]
    # 222: the owner says "us", the check says Minnesota: same country, different place; "us" is missed
    assert (report["correct"], report["wrong"], report["same_country"], report["found_on_none"], report["missed"]) == (
        1, 1, 1, 1, 3)
    assert report["checks"] == 2
    assert report["failed"] == {"333": "origin check failed: APIError"}
    assert report["cost_usd"] == pytest.approx(0.10)  # 0.05 + 0.03 + 0.02 spent by the failed check
    assert report["cost_per_check"] == pytest.approx(0.10 / 3)
    assert report["wrong_claims"] == [{
        "barcode": "111", "subject": "oats", "kind": "grown", "claimed": "France", "place_key": "fr",
        "expected": ["Canada"], "quote": "Grown in France.", "url": URL,
    }]
    assert report["found_on_none_claims"] == [{
        "barcode": "222", "subject": "oats", "kind": "grown", "claimed": "Canada", "place_key": "ca",
        "expected": [], "quote": "Grown in Canada.", "url": URL,
    }]
    assert report["same_country_claims"] == [{
        "barcode": "222", "subject": "product", "kind": "made", "claimed": "Minnesota", "place_key": "us-mn",
        "expected": ["United States"], "quote": "Made in Minnesota.", "url": URL,
    }]
    assert report["correct_claims"] == [{
        "barcode": "111", "subject": "product", "kind": "made", "claimed": "Italy", "place_key": "it",
        "expected": ["Italy"], "quote": "Made in Italy.", "url": URL,
    }]
    assert report["missed_answers"] == [
        {"barcode": "111", "subject": "oats", "kind": "grown", "expected": "Canada"},
        {"barcode": "111", "subject": "cocoa", "kind": "grown", "expected": "Colombia"},
        {"barcode": "222", "subject": "product", "kind": "made", "expected": "United States"},
    ]


def test_worst_case_uses_the_origin_search_cap(monkeypatch):
    monkeypatch.setenv("IB_ORIGIN_CHECK_MAX_SEARCHES", "7")
    get_settings.cache_clear()
    settings = get_settings()
    assert worst_case_usd(settings, "claude-haiku-5-5", 30) == pytest.approx(
        source_worst_case_usd(settings, "claude-haiku-5-5", 30, max_searches=7))
    assert worst_case_usd(settings, "claude-haiku-5-5", 2) == pytest.approx(2 * worst_case_usd(settings, "claude-haiku-5-5", 1))
    get_settings.cache_clear()


# -- ib draft-origin-gold / ib eval-origin-gold ------------------------------------------------------


def test_cli_draft_writes_candidates_and_never_overwrites(session, deps, tmp_path, monkeypatch):  # noqa: F811
    make(session, deps, code="0000000000101", text="oats, sugar")
    monkeypatch.setenv("IB_DATABASE_URL", session.get_bind().url.render_as_string(False))
    out = tmp_path / "gold-origins" / "candidates.jsonl"
    result = CliRunner().invoke(cli.app, ["draft-origin-gold", "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["barcode"] for r in rows] == ["0000000000101"]
    assert all(s["expected"] is None for s in rows[0]["subjects"])
    assert "wrote 1 candidate(s)" in result.output
    out.write_text("owner edits\n", encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["draft-origin-gold", "--out", str(out)])
    assert result.exit_code == 1 and "already exists" in result.output
    assert out.read_text(encoding="utf-8") == "owner edits\n"


class FakeRun:
    """Stands in for run_origin_check: records what it was asked and answers from a table."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, client, settings, facts, scope):
        self.calls.append((client, settings.origin_check_model, facts, scope))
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
        "111": outcome(made("Italy", "it"), grown(1, "France", "fr"), grown(2, "Brazil", "br"), cost=0.05),
        "222": CheckFailed("origin check failed: APIError", 0.02, 1),
        "444": outcome(made("Texas", "us-tx"), cost=0.04),
    })
    monkeypatch.setattr(cli, "run_origin_check", run)
    return client, run


def test_cli_eval_with_yes_runs_and_lists_wrong_and_missed(fake_eval, tmp_path):
    client, run = fake_eval
    gold = _gold_file(tmp_path, [FULL, record("222", subject(0, "", ("made", "us"))),
                                 record("333", subject(0, "", None)), record("444", subject(0, "", ("made", "us-mn")))])
    out = tmp_path / "report.json"
    result = CliRunner().invoke(cli.app, ["eval-origin-gold", str(gold), "--yes", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "3 answered record(s), 1 skipped (not answered yet)" in result.output
    worst = worst_case_usd(get_settings(), "claude-haiku-5-5", 3)
    assert f"worst case ${worst:.2f}" in result.output
    assert [(c[0], c[1], c[2].barcode) for c in run.calls] == [
        (client, "claude-haiku-5-5", "111"), (client, "claude-haiku-5-5", "222"), (client, "claude-haiku-5-5", "444"),
    ]
    text = result.output
    assert "wrong places claimed 1\nsame country, different place 1\n" in text
    assert "found where nobody states it 1, correct 1, missed 3" in text
    assert "444 product: claimed made Texas (us-tx), expected Minnesota" in text
    assert "111 product: claimed made Italy (it), expected Italy" in text  # the correct ones are listed too
    assert "111 oats: claimed grown France (fr), expected Canada" in text
    assert "111 sugar: claimed grown Brazil (br), nobody states it" in text
    assert "111 cocoa: expected grown Colombia, not claimed" in text
    assert "failed 1: 222 (origin check failed: APIError)" in text
    assert "cost $0.11" in text
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model"] == "claude-haiku-5-5" and report["wrong"] == 1 and report["same_country"] == 1


def test_cli_eval_uses_the_chosen_model_and_refuses_unpriced(fake_eval, tmp_path):
    _, run = fake_eval
    gold = _gold_file(tmp_path, [FULL])
    result = CliRunner().invoke(cli.app, ["eval-origin-gold", str(gold), "--yes", "--model", "claude-sonnet-5-5"])
    assert result.exit_code == 0, result.output
    assert run.calls[0][1] == "claude-sonnet-5-5"
    for model in ("claude-unknown", "gpt-6-luna"):
        result = CliRunner().invoke(cli.app, ["eval-origin-gold", str(gold), "--yes", "--model", model])
        assert result.exit_code == 1, model
    assert len(run.calls) == 1


def test_cli_eval_refuses_a_bad_gold_file_before_key_client_or_check(fake_eval, tmp_path, monkeypatch):
    _, run = fake_eval
    built = []
    monkeypatch.setattr(cli, "make_check_client", lambda settings: built.append(settings))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    gold = _gold_file(tmp_path, [record("444", subject(0, "", ("made", "atlantis")))])
    result = CliRunner().invoke(cli.app, ["eval-origin-gold", str(gold), "--yes"])
    assert result.exit_code == 1, result.output
    assert "refusing to run" in result.output and "ANTHROPIC_API_KEY" not in result.output
    assert re.search(r"barcode 444.*atlantis", result.output.replace("\n", " ")), result.output
    assert run.calls == [] and built == []


def test_cli_eval_with_yes_needs_the_api_key(fake_eval, tmp_path, monkeypatch):
    _, run = fake_eval
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = CliRunner().invoke(cli.app, ["eval-origin-gold", str(_gold_file(tmp_path, [FULL])), "--yes"])
    assert result.exit_code == 1 and "ANTHROPIC_API_KEY is not set" in result.output
    assert run.calls == []
