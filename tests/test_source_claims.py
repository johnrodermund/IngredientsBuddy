"""Per-product ingredient source claims: the tables, label claim rows and their rewrite on rebuild."""

from dataclasses import replace

import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, make_draft
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.models import Ingredient, Product, ProductIngredientSource, SourceCheck
from ingredientsbuddy.parsing import parse_ingredients
from ingredientsbuddy.scan import ScanDeps, build_result
from ingredientsbuddy.scoring.engine import load_rules
from ingredientsbuddy.scoring.nova import load_nova_markers
from ingredientsbuddy.sourcing import label_claims
from ingredientsbuddy.types import IngredientInfo, ResolvedItem

CODE = "0743659188728"
LABEL = "maltodextrin (corn), modified starch (rice), salt"
STARCHES = ["corn", "wheat", "potato", "tapioca"]

MALTO = IngredientInfo(
    id=1,
    canonical_name="maltodextrin",
    step=3,
    role="functional",
    step_reason=None,
    description=None,
    source_materials=tuple(STARCHES),
    allergens=(),
    source_unclear=True,
    references=(),
    status="ai",
)
STARCH = replace(MALTO, id=2, canonical_name="modified starch")
SALT = replace(MALTO, id=3, canonical_name="salt", source_materials=("salt",), source_unclear=False)


def test_label_claims():
    parsed, _ = parse_ingredients(LABEL)
    items = [ResolvedItem(p, info, 1.0) for p, info in zip(parsed, (MALTO, STARCH, SALT), strict=True)]
    assert label_claims(items) == [
        {"ingredient_id": 1, "label_name": "maltodextrin", "source_material": "corn", "matched": True,
         "evidence": "label", "quote": "corn"},
        {"ingredient_id": 2, "label_name": "modified starch", "source_material": "rice", "matched": False,
         "evidence": "label", "quote": "rice"},
    ]


def test_label_claims_one_row_per_stated_source():
    parsed, _ = parse_ingredients("maltodextrin (corn and/or wheat)")
    claims = label_claims([ResolvedItem(parsed[0], MALTO, 1.0)])
    assert [(c["source_material"], c["matched"], c["quote"]) for c in claims] == [
        ("corn", True, "corn and/or wheat"),
        ("wheat", True, "corn and/or wheat"),
    ]


# -- build_result writes label rows ------------------------------------------------------------

DRAFTS = {
    "maltodextrin": make_draft("maltodextrin", step=3, source_materials=STARCHES, source_unclear=True),
    "modified starch": make_draft("modified starch", step=3, source_materials=STARCHES, source_unclear=True),
    "salt": make_draft("salt", step=2, source_materials=["salt"]),
}


@pytest.fixture
def deps():
    settings = get_settings()
    embedder, llm = FakeEmbedder(), FakeLLM(DRAFTS)
    return ScanDeps(
        off=None,  # type: ignore[arg-type]  # build_result never fetches
        kb_factory=lambda s: KnowledgeBase(s, embedder, llm, FakeBudget(), settings),
        rules=load_rules(),
        markers=load_nova_markers(),
    )


@pytest.fixture
def product(session):
    p = Product(barcode=CODE, name="Snack", ingredients_text=LABEL)
    session.add(p)
    session.commit()
    return p


def _rows(session, evidence="label"):
    return sorted(
        (r.label_name, r.source_material, r.matched, r.quote)
        for r in session.scalars(
            select(ProductIngredientSource).where(
                ProductIngredientSource.barcode == CODE, ProductIngredientSource.evidence == evidence
            )
        )
    )


def _ingredient_id(session, name):
    return session.scalars(select(Ingredient.id).where(Ingredient.canonical_name == name)).one()


def test_build_result_writes_label_rows(session, deps, product):
    build_result(session, deps, product)
    assert _rows(session) == [
        ("maltodextrin", "corn", True, "corn"),
        ("modified starch", "rice", False, "rice"),
    ]
    rows = session.scalars(select(ProductIngredientSource)).all()
    assert {r.ingredient_id for r in rows} == {
        _ingredient_id(session, "maltodextrin"), _ingredient_id(session, "modified starch")
    }
    assert all(r.status is None and r.check_id is None and r.created_at is not None for r in rows)


def test_rebuild_replaces_label_rows_and_keeps_web_rows(session, deps, product):
    build_result(session, deps, product)
    check = SourceCheck(barcode=CODE, scope=None, status="done", client_hash="h")
    session.add(check)
    session.flush()
    session.add(ProductIngredientSource(
        barcode=CODE, ingredient_id=_ingredient_id(session, "salt"), label_name="salt",
        source_material="sea salt", evidence="web", quote="from the sea", url="https://example.com",
        title="Example", status="unreviewed", check_id=check.id,
    ))
    session.commit()

    product.ingredients_text = "maltodextrin (wheat), modified starch, salt"
    build_result(session, deps, product)
    assert _rows(session) == [("maltodextrin", "wheat", True, "wheat")]
    assert _rows(session, "web") == [("salt", "sea salt", True, "from the sea")]


def test_unsaved_build_writes_no_claims(session, deps, product):
    build_result(session, deps, product, save=False)
    assert session.scalars(select(ProductIngredientSource)).all() == []


def test_web_claim_needs_a_check_and_status(session, product):
    salt = Ingredient(canonical_name="salt", status="ai")
    session.add(salt)
    session.commit()
    session.add(ProductIngredientSource(
        barcode=CODE, ingredient_id=salt.id, label_name="salt", source_material="sea salt",
        evidence="web", status="unreviewed",
    ))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(ProductIngredientSource(
        barcode=CODE, ingredient_id=salt.id, label_name="salt", source_material="salt",
        evidence="label", status="unreviewed",
    ))
    with pytest.raises(IntegrityError):
        session.commit()  # a label claim has neither a check nor a review status
    session.rollback()


def test_one_running_check_per_product_and_scope(session):
    session.add(SourceCheck(barcode=CODE, scope=None, status="running", client_hash="a"))
    session.add(SourceCheck(barcode=CODE, scope=7, status="running", client_hash="a"))
    session.commit()
    session.add(SourceCheck(barcode=CODE, scope=None, status="running", client_hash="b"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(SourceCheck(barcode=CODE, scope=None, status="done", client_hash="b"))
    session.commit()  # only running rows are unique

