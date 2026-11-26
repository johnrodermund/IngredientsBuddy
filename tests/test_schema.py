import pytest
from sqlalchemy import text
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
