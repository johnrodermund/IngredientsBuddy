import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import typer
from fakes import FakeEmbedder
from sqlalchemy import func, select
from typer.testing import CliRunner

from ingredientsbuddy import categories, cli, seeding
from ingredientsbuddy.cli import app, parquet_source
from ingredientsbuddy.kb_transfer import KbFormatError, export_kb, import_kb
from ingredientsbuddy.models import Ingredient, IngredientAlias

URL = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"


# -- parquet_source --------------------------------------------------------------


def test_parquet_source_accepts_local_file_and_https(tmp_path):
    f = tmp_path / "food.parquet"
    f.write_bytes(b"x")
    assert parquet_source(str(f)) == str(f)
    assert parquet_source(URL) == URL


@pytest.mark.parametrize("bad", ["http://example.com/food.parquet", "ftp://example.com/food.parquet", "nope.parquet"])
def test_parquet_source_rejects_bad_values(bad):
    with pytest.raises(typer.BadParameter):
        parquet_source(bad)


def test_cli_rejects_http_parquet():
    result = CliRunner().invoke(app, ["build-categories", "--parquet", "http://example.com/x.parquet"])
    assert result.exit_code != 0


# -- httpfs only for URLs --------------------------------------------------------


class _FakeCon:
    def __init__(self):
        self.sql = []

    def execute(self, sql, params=None):
        self.sql.append(sql.strip())
        return self

    def fetchall(self):
        return []

    def close(self):
        pass


CDN = "https://us.aws.cdn.hf.co/repos/food.parquet?sig=a*b"


def _run_both(monkeypatch, tmp_path, source):
    con = _FakeCon()
    monkeypatch.setattr(categories, "resolve_final_url", lambda url, ua="", transport=None: CDN)
    monkeypatch.setattr(categories, "duckdb_connect", lambda temp_dir: con)
    monkeypatch.setattr(seeding, "duckdb_connect", lambda temp_dir: con)
    categories.build_category_averages(source, tmp_path / "c.csv", 30)
    seeding.build_seed_list(source, tmp_path / "s.csv")
    return con


def test_httpfs_loaded_for_urls(monkeypatch, tmp_path):
    con = _run_both(monkeypatch, tmp_path, URL)
    assert con.sql.count("INSTALL httpfs") == 2 and con.sql.count("LOAD httpfs") == 2
    assert con.sql[0] == "INSTALL httpfs"
    for setting in ("http_retries=8", "http_retry_wait_ms=2000", "http_retry_backoff=2",
                    "allow_asterisks_in_http_paths=true"):
        assert f"SET {setting}" in con.sql
    created = [q for q in con.sql if q.startswith("CREATE TEMP TABLE us_rows")]
    assert len(created) == 2 and all("SELECT *" not in q.upper() for q in created)


def test_queries_run_on_the_temp_table_not_the_parquet(monkeypatch, tmp_path):
    con = _run_both(monkeypatch, tmp_path, URL)
    reads = [q for q in con.sql if "read_parquet" in q]
    assert len(reads) == 2 and all(q.startswith("CREATE TEMP TABLE") for q in reads)
    assert any("FROM us_rows" in q for q in con.sql if not q.startswith("CREATE"))


def _transport(handler):
    return httpx.MockTransport(handler)


def test_resolve_final_url_follows_redirect_with_user_agent():
    seen = []

    def handler(request):
        seen.append((request.method, request.headers["user-agent"]))
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": CDN})
        return httpx.Response(200)

    assert categories.resolve_final_url(URL, "UA/1", _transport(handler)) == CDN
    assert seen == [("HEAD", "UA/1"), ("HEAD", "UA/1")]


def test_resolve_final_url_rejects_non_https_final():
    def handler(request):
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "http://cdn.example.com/f.parquet"})
        return httpx.Response(200)

    with pytest.raises(ValueError, match="non-https"):
        categories.resolve_final_url(URL, "UA", _transport(handler))


def test_local_build_materializes_us_rows_and_disables_progress_bar(tmp_path):
    con = categories.duckdb_connect(tmp_path / "t")
    try:
        assert con.execute("SELECT current_setting('enable_progress_bar')").fetchone()[0] is False
        pq = tmp_path / "f.parquet"
        con.execute("COPY (SELECT ['en:united-states'] AS countries_tags, ['a'] AS tags "
                    "UNION ALL SELECT ['en:france'], ['b']) TO '" + pq.as_posix() + "' (FORMAT parquet)")
        table = categories.load_us_rows(con, pq, "tags")
        assert con.execute(f"SELECT tags FROM {table}").fetchall() == [(["a"],)]
    finally:
        con.close()


def test_httpfs_not_loaded_for_local_files(monkeypatch, tmp_path):
    con = _run_both(monkeypatch, tmp_path, tmp_path / "f.parquet")
    assert not any("httpfs" in s for s in con.sql)


def test_queries_are_column_pruned():
    import inspect

    for fn in (categories.build_category_averages, seeding.build_seed_list):
        assert "SELECT *" not in inspect.getsource(fn).upper()


def test_additives_taxonomy_url_uses_timeout_and_user_agent(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"en:e330": {"name": {"en": "Citric acid"}}}

    def fake_get(url, **kw):
        seen.update(url=url, **kw)
        return Resp()

    monkeypatch.setattr(seeding.httpx, "get", fake_get)
    assert seeding.load_additive_names("https://x.test/a.json", "UA/1") == {"en:e330": "Citric acid"}
    assert seen["timeout"] == 30 and seen["headers"] == {"User-Agent": "UA/1"}


# -- knowledge base transfer -----------------------------------------------------

T1 = datetime(2026, 1, 1, tzinfo=UTC)
T2 = datetime(2026, 2, 1, tzinfo=UTC)


def _ing(session, name, status="ai", aliases=(), reviewed_at=None, **kw):
    fields = dict(
        short_label=f"{name} label", step=2, default_role="functional", step_reason="r", description="d",
        source_materials=["corn"], allergens=[], allergens_possible=["soybeans"],
        primary_function="base_food", source_unclear=False, references=[{"title": "t", "url": "u"}],
        needs_review=False, review_note=None,
    )
    fields.update(kw)
    ing = Ingredient(canonical_name=name, status=status, reviewed_at=reviewed_at, **fields)
    session.add(ing)
    session.flush()
    emb = FakeEmbedder()
    for a in (name, *aliases):
        session.add(IngredientAlias(ingredient_id=ing.id, name=a, embedding=emb.embed([a])[0]))
    session.commit()
    return ing


def _clear(session):
    session.query(IngredientAlias).delete()
    session.query(Ingredient).delete()
    session.commit()


def _snapshot(session):
    out = {}
    for ing in session.scalars(select(Ingredient)):
        names = sorted(session.scalars(select(IngredientAlias.name).where(IngredientAlias.ingredient_id == ing.id)))
        out[ing.canonical_name] = (
            {
                c.name: getattr(ing, c.name)
                for c in Ingredient.__table__.columns
                if c.name not in ("id", "created_at", "updated_at", "times_seen")
            },
            names,
        )
    return out


def _lines(path: Path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_export_format_header_and_skips_pending(session, tmp_path):
    _ing(session, "citric acid", aliases=["e330"], times_seen=7)
    _ing(session, "salt", status="reviewed", reviewed_at=T1, needs_review=True, review_note="n")
    session.add(Ingredient(canonical_name="pending thing", status="pending_research"))
    session.commit()
    out = tmp_path / "kb.jsonl"
    assert export_kb(session, out) == 2
    header, *rows = _lines(out)
    assert header["format"] == "ingredientsbuddy-kb" and header["version"] == 1 and header["exported_at"]
    assert [r["canonical_name"] for r in rows] == ["citric acid", "salt"]
    citric = rows[0]
    assert citric["key"] == "citric acid" and citric["aliases"] == ["citric acid", "e330"]
    assert citric["primary_function"] == "base_food" and citric["allergens_possible"] == ["soybeans"]
    assert "times_seen" not in citric and "embedding" not in citric
    assert rows[1]["reviewed_at"] == T1.isoformat() and rows[1]["review_note"] == "n" and rows[1]["needs_review"]


def _write(path, rows, header=None):
    header = header or {"format": "ingredientsbuddy-kb", "version": 1, "exported_at": "x"}
    path.write_text("\n".join(json.dumps(r) for r in [header, *rows]) + "\n", "utf-8")


def _rec(name, status="ai", aliases=(), reviewed_at=None, **kw):
    rec = dict(
        canonical_name=name, key=name, short_label="L", step=3, default_role="cosmetic", step_reason="r2",
        description="d2", source_materials=[], allergens=["milk"], allergens_possible=[],
        primary_function="colorant", source_unclear=False, references=[], status=status,
        needs_review=False, review_note=None,
        reviewed_at=reviewed_at.isoformat() if reviewed_at else None, aliases=list(aliases),
    )
    rec.update(kw)
    return rec


def test_import_inserts_and_is_idempotent(session, tmp_path):
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("annatto", aliases=["e160b"])])
    r = import_kb(session, FakeEmbedder(), path)
    assert (r.inserted, r.updated, r.skipped_reviewed, r.alias_conflicts) == (1, 0, 0, 0)
    ing = session.scalar(select(Ingredient))
    assert ing.allergens == ["milk"] and ing.primary_function == "colorant" and ing.times_seen == 0
    aliases = session.scalars(select(IngredientAlias).order_by(IngredientAlias.name)).all()
    assert [a.name for a in aliases] == ["annatto", "e160b"] and all(a.embedding is not None for a in aliases)
    again = import_kb(session, FakeEmbedder(), path)
    assert (again.inserted, again.updated, again.skipped_reviewed, again.alias_conflicts) == (0, 0, 0, 0)
    assert not again.changed


def test_import_updates_ai_and_pending_rows_keeping_times_seen(session, tmp_path):
    _ing(session, "annatto", times_seen=9)
    session.add(Ingredient(canonical_name="turmeric", status="pending_research", times_seen=2))
    session.commit()
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("annatto"), _rec("turmeric")])
    r = import_kb(session, FakeEmbedder(), path)
    assert (r.inserted, r.updated) == (0, 2)
    session.expire_all()
    a, t = (session.scalar(select(Ingredient).where(Ingredient.canonical_name == n)) for n in ("annatto", "turmeric"))
    assert (a.times_seen, t.times_seen) == (9, 2)
    assert a.description == "d2" and t.status == "ai" and t.allergens == ["milk"]


def test_reviewed_row_is_never_replaced_by_ai(session, tmp_path):
    _ing(session, "salt", status="reviewed", reviewed_at=T1, description="mine")
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("salt", status="ai")])
    r = import_kb(session, FakeEmbedder(), path)
    assert (r.updated, r.skipped_reviewed) == (0, 1)
    session.expire_all()
    ing = session.scalar(select(Ingredient))
    assert ing.status == "reviewed" and ing.description == "mine"


def test_reviewed_replaced_only_by_newer_reviewed(session, tmp_path):
    _ing(session, "salt", status="reviewed", reviewed_at=T2, description="mine")
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("salt", status="reviewed", reviewed_at=T1)])
    assert import_kb(session, FakeEmbedder(), path).skipped_reviewed == 1
    _write(path, [_rec("salt", status="reviewed", reviewed_at=datetime(2026, 3, 1, tzinfo=UTC))])
    r = import_kb(session, FakeEmbedder(), path)
    assert r.updated == 1
    session.expire_all()
    assert session.scalar(select(Ingredient)).description == "d2"


def test_alias_merge_and_conflict(session, tmp_path):
    _ing(session, "salt", aliases=["table salt"])
    path = tmp_path / "kb.jsonl"
    _write(
        path,
        [
            _rec("sodium chloride", aliases=["table salt", "nacl"]),
            _rec("salt", aliases=["sea salt"]),
            _rec("potassium chloride", aliases=["salt substitute", "sodium chloride"]),  # another incoming key
        ],
    )
    r = import_kb(session, FakeEmbedder(), path)
    assert r.alias_conflicts == 2
    owner = dict(
        session.execute(
            select(IngredientAlias.name, Ingredient.canonical_name).join(
                Ingredient, Ingredient.id == IngredientAlias.ingredient_id
            )
        ).all()
    )
    assert owner["table salt"] == "salt"  # left alone
    assert owner["nacl"] == "sodium chloride" and owner["sea salt"] == "salt"
    assert owner["salt substitute"] == "potassium chloride"
    assert owner["sodium chloride"] == "sodium chloride"


def test_bad_header_rejected(session, tmp_path):
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("x")], header={"format": "other", "version": 1})
    with pytest.raises(KbFormatError):
        import_kb(session, FakeEmbedder(), path)
    _write(path, [_rec("x")], header={"format": "ingredientsbuddy-kb", "version": 2})
    with pytest.raises(KbFormatError):
        import_kb(session, FakeEmbedder(), path)
    path.write_text("not json\n", "utf-8")
    with pytest.raises(KbFormatError):
        import_kb(session, FakeEmbedder(), path)
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 0


def test_round_trip_into_empty_database(session, tmp_path):
    _ing(session, "citric acid", aliases=["e330", "sour salt"])
    _ing(session, "salt", status="reviewed", reviewed_at=T1, needs_review=False, review_note="ok")
    _ing(session, "flag me", needs_review=True, review_note="models disagree", allergens=["milk"])
    _ing(
        session, "natural flavor", source_unclear=True, allergens=["milk"], allergens_possible=["soybeans", "wheat"],
        source_materials=["soy", "wheat"],
    )
    before = _snapshot(session)
    out = tmp_path / "kb.jsonl"
    export_kb(session, out)
    _clear(session)
    r = import_kb(session, FakeEmbedder(), out)
    assert r.inserted == 4 and r.alias_conflicts == 0
    session.expire_all()
    assert _snapshot(session) == before


def test_import_kb_cli_bad_header_exits_1(tmp_path):
    path = tmp_path / "kb.jsonl"
    _write(path, [], header={"format": "nope"})
    result = CliRunner().invoke(app, ["import-kb", "--path", str(path)])
    assert result.exit_code == 1 and "ingredientsbuddy-kb" in result.output


def test_import_kb_cli_rescores_when_changed(session, tmp_path, monkeypatch):
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("annatto")])
    monkeypatch.setattr(cli, "FastEmbedder", FakeEmbedder)
    calls = []
    monkeypatch.setattr(cli, "rescore_all", lambda s, d: calls.append(1) or 0)
    monkeypatch.setattr(cli, "build_default_deps", lambda: None)
    out = CliRunner().invoke(app, ["import-kb", "--path", str(path)]).output
    assert "inserted 1, updated 0, skipped-reviewed 0, alias-conflicts 0" in out
    CliRunner().invoke(app, ["import-kb", "--path", str(path)])
    assert calls == [1]


def test_record_whose_key_is_another_ingredients_alias_updates_it(session, tmp_path):
    _ing(session, "salt", aliases=["table salt"], times_seen=4)
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("table salt", allergens=[], description="from alias")])
    r = import_kb(session, FakeEmbedder(), path)
    assert (r.inserted, r.updated, r.alias_conflicts) == (0, 1, 0)
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 1
    session.expire_all()
    ing = session.scalar(select(Ingredient))
    assert ing.canonical_name == "salt" and ing.description == "from alias" and ing.times_seen == 4


def test_alias_matched_reviewed_row_stays_protected(session, tmp_path):
    _ing(session, "salt", status="reviewed", reviewed_at=T1, aliases=["table salt"], description="mine")
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("table salt")])
    r = import_kb(session, FakeEmbedder(), path)
    assert (r.inserted, r.skipped_reviewed) == (0, 1)
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 1


def test_ai_over_ai_unions_allergens(session, tmp_path):
    _ing(session, "annatto", allergens=["milk"], allergens_possible=["soybeans", "wheat"])
    path = tmp_path / "kb.jsonl"
    _write(path, [_rec("annatto", allergens=["wheat"], allergens_possible=["soybeans", "milk", "eggs"])])
    assert import_kb(session, FakeEmbedder(), path).updated == 1
    session.expire_all()
    ing = session.scalar(select(Ingredient))
    assert ing.allergens == ["milk", "wheat"] and ing.allergens_possible == ["soybeans", "eggs"]
    assert ing.description == "d2"
    assert import_kb(session, FakeEmbedder(), path).updated == 0


def test_read_kb_rejects_string_aliases(session, tmp_path):
    path = tmp_path / "kb.jsonl"
    _write(path, [{**_rec("x"), "aliases": "x"}])
    with pytest.raises(KbFormatError, match="aliases"):
        import_kb(session, FakeEmbedder(), path)


@pytest.mark.parametrize(
    "bad",
    [
        {"allergens": "milk"},
        {"allergens": [1]},
        {"allergens": ["peanuts_typo"]},
        {"allergens_possible": ["nope"]},
        {"source_materials": "corn"},
        {"references": {}},
    ],
)
def test_read_kb_rejects_bad_list_fields(session, tmp_path, bad):
    path = tmp_path / "kb.jsonl"
    _write(path, [{**_rec("x"), **bad}])
    with pytest.raises(KbFormatError, match="line 2"):
        import_kb(session, FakeEmbedder(), path)
