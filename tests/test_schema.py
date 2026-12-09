import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.types import IngredientInfo


def test_migration_creates_tables_and_vector(session):
    names = set(session.execute(text("select tablename from pg_tables where schemaname='public'")).scalars())
    assert {"ingredient", "ingredient_alias", "product", "product_ingredient",
            "wanted_barcode", "category_average", "ai_spend"} <= names
    assert session.execute(text("select extname from pg_extension where extname='vector'")).scalar() == "vector"


def test_alias_embedding_has_hnsw_cosine_index(session):
    definition = session.execute(
        text("select indexdef from pg_indexes where indexname='ingredient_alias_embedding_hnsw'")
    ).scalar()
    assert "hnsw" in definition and "vector_cosine_ops" in definition


def test_alias_name_unique(session):
    ing = Ingredient(canonical_name="salt", status="ai"); session.add(ing); session.flush()
    session.add_all([IngredientAlias(ingredient_id=ing.id, name="salt"), IngredientAlias(ingredient_id=ing.id, name="salt")])
    with pytest.raises(IntegrityError): session.flush()


def test_ingredient_info_from_orm(session):
    ing = Ingredient(canonical_name="salt", status="reviewed", step=1, default_role="functional")
    session.add(ing); session.flush(); session.refresh(ing)
    info = IngredientInfo.from_orm(ing)
    assert (info.canonical_name, info.step, info.role, info.status) == ("salt", 1, "functional", "reviewed")
    assert info.allergens == () and info.references == () and info.source_unclear is False


def test_settings_reads_env(monkeypatch):
    monkeypatch.setenv("IB_DAILY_AI_BUDGET_USD", "5"); get_settings.cache_clear()
    assert get_settings().daily_ai_budget_usd == 5.0


def test_migration_adds_allergens_possible_and_primary_function(session):
    cols = dict(session.execute(text(
        "select column_name, column_default from information_schema.columns where table_name='ingredient'"
    )).all())
    assert "allergens_possible" in cols and "'{}'" in cols["allergens_possible"]
    assert "primary_function" in cols
    ing = Ingredient(canonical_name="lecithin", status="ai", allergens=["soybeans"])
    session.add(ing); session.flush(); session.refresh(ing)
    assert ing.allergens == ["soybeans"] and ing.allergens_possible == []  # existing rows: all definite
    info = IngredientInfo.from_orm(ing)
    assert info.allergens == ("soybeans",) and info.allergens_possible == () and info.primary_function is None


# --- Task 18 fix round 1: migration 0004 data moves -------------------------------------------

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from conftest import ROOT, TEST_DB_URL  # noqa: E402


def _alembic():
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL.replace("%", "%%"))
    return cfg


def _rows(engine, cols):
    with engine.connect() as conn:
        return {r[0]: tuple(r[1:]) for r in conn.execute(text(f"select canonical_name, {cols} from ingredient"))}


@pytest.fixture
def at_0003(engine, session):
    """The test DB migrated down to 0003 (before allergens_possible); back at head afterwards.

    `session` is requested only for its teardown, which truncates every table."""
    session.close()
    command.downgrade(_alembic(), "0003")
    try:
        yield engine
    finally:
        command.upgrade(_alembic(), "head")


def test_upgrade_moves_unclear_v1_allergens_to_possible(at_0003):
    with at_0003.begin() as conn:
        conn.execute(text(
            "insert into ingredient (canonical_name, status, allergens, source_unclear) values "
            "('caramel color', 'ai', '{corn}', true), ('whey', 'ai', '{milk}', false)"
        ))
    command.upgrade(_alembic(), "head")
    rows = _rows(at_0003, "allergens, allergens_possible")
    assert rows["caramel color"] == ([], ["corn"])  # an unclear v1 row: was "may contain", stays so
    assert rows["whey"] == (["milk"], [])  # a clear v1 row keeps its allergens as definite
    from sqlalchemy.orm import Session as OrmSession

    from ingredientsbuddy.allergens import check_allergens
    from ingredientsbuddy.parsing import ParsedIngredient
    from ingredientsbuddy.types import ResolvedItem

    with OrmSession(at_0003) as s:
        ing = s.scalars(select(Ingredient).where(Ingredient.canonical_name == "caramel color")).one()
        item = ResolvedItem(ParsedIngredient(raw="caramel color", name="caramel color", position=0, minor=False),
                            IngredientInfo.from_orm(ing), 1.0)
    corn = next(r for r in check_allergens([item], [], []).results if r.key == "corn")
    assert corn.state == "may_contain"


def test_downgrade_folds_possible_into_allergens_and_round_trip_loses_nothing(at_0003):
    command.upgrade(_alembic(), "head")
    with at_0003.begin() as conn:
        conn.execute(text(
            "insert into ingredient (canonical_name, status, allergens, allergens_possible, source_unclear) values "
            "('lecithin', 'ai', '{}', '{soybeans,eggs}', true), "
            "('whey', 'ai', '{milk}', '{}', false), "
            "('mixed', 'ai', '{milk}', '{milk,soybeans}', false)"
        ))
    before = {n: set(a) | set(p) for n, (a, p) in _rows(at_0003, "allergens, allergens_possible").items()}
    command.downgrade(_alembic(), "0003")
    down = _rows(at_0003, "allergens")
    assert sorted(down["lecithin"][0]) == ["eggs", "soybeans"]  # never hidden by a rollback
    assert sorted(down["mixed"][0]) == ["milk", "soybeans"]  # distinct union
    assert down["whey"][0] == ["milk"]
    command.upgrade(_alembic(), "head")
    after = _rows(at_0003, "allergens, allergens_possible")
    assert {n: set(a) | set(p) for n, (a, p) in after.items()} == before  # no allergen lost
    assert after["lecithin"][0] == [] and sorted(after["lecithin"][1]) == ["eggs", "soybeans"]  # still possible


# --- Task 19: migration 0005 (the seeding review list) ------------------------------------


def _columns(engine):
    with engine.connect() as conn:
        return dict(conn.execute(text(
            "select column_name, is_nullable from information_schema.columns where table_name='ingredient'"
        )).all())


@pytest.fixture
def at_0004(engine, session):
    """The test DB migrated down to 0004 (before the review columns); back at head afterwards."""
    session.close()
    command.downgrade(_alembic(), "0004")
    try:
        yield engine
    finally:
        command.upgrade(_alembic(), "head")


def test_migration_0005_down_drops_and_up_adds_review_columns(at_0004):
    cols = _columns(at_0004)
    assert "needs_review" not in cols and "review_note" not in cols
    with at_0004.begin() as conn:
        conn.execute(text("insert into ingredient (canonical_name, status) values ('salt', 'ai')"))
    command.upgrade(_alembic(), "head")
    cols = _columns(at_0004)
    assert cols["needs_review"] == "NO" and cols["review_note"] == "YES"
    assert _rows(at_0004, "needs_review, review_note")["salt"] == (False, None)  # existing rows not flagged
    with at_0004.begin() as conn:
        conn.execute(text("update ingredient set needs_review = true, review_note = 'n'"))
    command.downgrade(_alembic(), "0004")
    assert "needs_review" not in _columns(at_0004) and "review_note" not in _columns(at_0004)
    assert set(_rows(at_0004, "status")) == {"salt"}  # the row itself survives the downgrade


def test_engine_pool_is_sized_from_settings(monkeypatch):
    from ingredientsbuddy.config import Settings
    from ingredientsbuddy.db import make_engine

    fields = Settings.model_fields
    assert (fields["db_pool_size"].default, fields["db_max_overflow"].default,
            fields["db_pool_timeout_s"].default) == (10, 10, 10.0)
    monkeypatch.setenv("IB_DB_POOL_SIZE", "7")
    monkeypatch.setenv("IB_DB_MAX_OVERFLOW", "3")
    monkeypatch.setenv("IB_DB_POOL_TIMEOUT_S", "4")
    get_settings.cache_clear()
    settings = get_settings()
    engine = make_engine(settings.database_url, settings)
    try:
        assert engine.pool.size() == 7 and engine.pool._max_overflow == 3 and engine.pool._timeout == 4.0
    finally:
        engine.dispose()


def test_product_source_defaults_off_and_is_checked(session):
    from sqlalchemy import text

    session.execute(text("INSERT INTO product (barcode) VALUES ('0012345678905')"))
    assert session.execute(text("SELECT source FROM product")).scalar() == "off"
    with pytest.raises(IntegrityError):
        session.execute(text("UPDATE product SET source = 'web'"))
        session.flush()


def test_product_source_allows_user_values(session):
    from sqlalchemy import text

    session.execute(text("INSERT INTO product (barcode, source) VALUES ('1', 'user'), ('2', 'off+user')"))
    session.flush()
    with pytest.raises(IntegrityError):
        session.execute(text("INSERT INTO product (barcode, source) VALUES ('3', 'web')"))
        session.flush()


def test_schema_has_place_columns(session):
    cols = dict(session.execute(text(
        "select column_name, is_nullable from information_schema.columns where table_name='product'"
    )).all())
    assert cols["origins"] == "YES" and cols["manufacturing_places"] == "YES"
    session.execute(text("INSERT INTO product (barcode) VALUES ('0012345678905')"))
    row = session.execute(text("SELECT origins, manufacturing_places FROM product")).one()
    assert row == (None, None)  # no server default: old rows stay null


def test_origin_check_tables(session):
    one_running = session.execute(
        text("select indexdef from pg_indexes where indexname='origin_check_one_running'")
    ).scalar()
    assert "UNIQUE" in one_running and "(barcode)" in one_running and "'running'" in one_running
    session.execute(text("INSERT INTO product (barcode) VALUES ('0012345678905')"))
    session.execute(text("INSERT INTO origin_check (barcode, client_hash) VALUES ('0012345678905', 'h')"))
    check_id = session.execute(text("SELECT id FROM origin_check")).scalar()
    assert session.execute(text("SELECT status, flagged, searches FROM origin_check")).one() == ("running", False, 0)
    with pytest.raises(IntegrityError), session.begin_nested():  # one running check per product
        session.execute(text("INSERT INTO origin_check (barcode, client_hash) VALUES ('0012345678905', 'x')"))
    claim = (
        "INSERT INTO product_origin_claim (barcode, kind, place_text, status, check_id) "
        "VALUES ('0012345678905', :kind, :place, :status, :check)"
    )
    session.execute(text(claim), {"kind": "made", "place": "Italy", "status": "unreviewed", "check": check_id})
    bad = (("sold", "Italy", "unreviewed"), ("made", "Italy", "maybe"), ("made", "x" * 81, "reviewed"))
    for kind, place, status in bad:
        with pytest.raises(IntegrityError), session.begin_nested():
            session.execute(text(claim), {"kind": kind, "place": place, "status": status, "check": check_id})
    session.execute(text("DELETE FROM origin_check"))  # claims go with their check
    assert session.execute(text("SELECT count(*) FROM product_origin_claim")).scalar() == 0
