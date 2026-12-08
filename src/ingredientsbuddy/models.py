from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Integer,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Numeric,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

TZ = DateTime(timezone=True)


class Base(DeclarativeBase):
    pass


class Ingredient(Base):
    __tablename__ = "ingredient"
    __table_args__ = (
        CheckConstraint("step between 1 and 5", name="ingredient_step_range"),
        CheckConstraint("default_role in ('functional','cosmetic')", name="ingredient_role"),
        CheckConstraint("status in ('ai','reviewed','pending_research')", name="ingredient_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    canonical_name: Mapped[str] = mapped_column(Text, unique=True)
    short_label: Mapped[str | None] = mapped_column(Text)
    step: Mapped[int | None] = mapped_column(SmallInteger)
    default_role: Mapped[str | None] = mapped_column(Text)
    step_reason: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    source_materials: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default="{}", default=list
    )
    allergens: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}", default=list)  # definite
    allergens_possible: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}", default=list)
    primary_function: Mapped[str | None] = mapped_column(Text)
    source_unclear: Mapped[bool] = mapped_column(server_default="false", default=False)
    references: Mapped[list[dict[str, str]]] = mapped_column(
        JSONB, server_default="[]", default=list
    )
    status: Mapped[str] = mapped_column(Text)
    # Set by `ib seed` when its two research models disagree (DualResearchLLM); cleared when the
    # owner saves the ingredient as reviewed. Admin only: never exported or shown publicly.
    needs_review: Mapped[bool] = mapped_column(server_default="false", default=False)
    review_note: Mapped[str | None] = mapped_column(Text)
    times_seen: Mapped[int] = mapped_column(server_default="0", default=0)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now(), onupdate=func.now())
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)


class IngredientAlias(Base):
    __tablename__ = "ingredient_alias"
    __table_args__ = (
        Index(
            "ingredient_alias_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    ingredient_id: Mapped[int] = mapped_column(ForeignKey("ingredient.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(Text, unique=True)
    embedding: Mapped[Any] = mapped_column(Vector(384), nullable=True)


class Product(Base):
    __tablename__ = "product"
    __table_args__ = (
        CheckConstraint(
            "source in ('off','usda','off+usda','user','off+user')", name="product_source"
        ),
    )

    barcode: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str | None] = mapped_column(Text)
    brand: Mapped[str | None] = mapped_column(Text)
    off_categories: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default="{}", default=list
    )
    ingredients_text: Mapped[str | None] = mapped_column(Text)
    nutriments: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", default=dict)
    serving_quantity: Mapped[Decimal | None] = mapped_column(Numeric)
    allergens_tags: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default="{}", default=list
    )
    traces_tags: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}", default=list)
    nova_group: Mapped[int | None] = mapped_column(SmallInteger)
    product_type: Mapped[str | None] = mapped_column(Text)
    image_url: Mapped[str | None] = mapped_column(Text)
    # Open Food Facts' "Ingredients from" and "Made in" lists; null for rows stored before them.
    origins: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    manufacturing_places: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    fetched_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    last_scanned_at: Mapped[datetime | None] = mapped_column(TZ)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    rules_version: Mapped[str | None] = mapped_column(Text)
    # Where the data came from: off, usda (USDA FoodData Central), off+usda (OFF filled by USDA),
    # user (added by a shopper from label photos) or off+user (OFF filled by a shopper).
    source: Mapped[str] = mapped_column(Text, server_default="off", default="off")
    # Set when the owner approves a shopper's "score it anyway": food whatever OFF's categories say.
    food_override: Mapped[bool] = mapped_column(server_default="false", default=False)
    # Products with no barcode only: sorted cleaned ingredient names, for "is this the same product?".
    ingredient_names: Mapped[list[str] | None] = mapped_column(ARRAY(Text))


class ProductIngredient(Base):
    __tablename__ = "product_ingredient"

    barcode: Mapped[str] = mapped_column(
        ForeignKey("product.barcode", ondelete="CASCADE"), primary_key=True
    )
    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey("ingredient.id", ondelete="CASCADE"), primary_key=True, index=True
    )


class WantedBarcode(Base):
    __tablename__ = "wanted_barcode"
    __table_args__ = (
        CheckConstraint("reason in ('not_found','no_ingredients')", name="wanted_reason"),
    )

    barcode: Mapped[str] = mapped_column(Text, primary_key=True)
    reason: Mapped[str] = mapped_column(Text)
    first_seen: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    last_seen: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    times_requested: Mapped[int] = mapped_column(server_default="1", default=1)


class CategoryAverage(Base):
    __tablename__ = "category_average"

    category_tag: Mapped[str] = mapped_column(Text, primary_key=True)
    label: Mapped[str] = mapped_column(Text)
    product_count: Mapped[int]
    stats: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", default=dict)


class AiSpend(Base):
    __tablename__ = "ai_spend"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    usd: Mapped[Decimal] = mapped_column(Numeric, server_default="0", default=Decimal(0))


class LabelSubmission(Base):
    """A shopper's label-photo submission (the text they confirmed; photos are never stored)."""

    __tablename__ = "label_submission"
    __table_args__ = (
        CheckConstraint(
            "status in ('pending','approved','rejected','superseded')", name="label_submission_status"
        ),
        Index(
            "label_submission_one_pending",
            "barcode",
            unique=True,
            postgresql_where=text("status = 'pending'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(Text, index=True)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    status: Mapped[str] = mapped_column(Text, server_default="pending", default="pending")
    read_json: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", default=dict)
    saved_json: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", default=dict)
    client_hash: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric, server_default="0", default=0)
    filled_fields: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}", default=list)
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)
    review_note: Mapped[str | None] = mapped_column(Text)


class ScoreRequest(Base):
    """A shopper asked to score a product we call not food. The owner approves or rejects it."""

    __tablename__ = "score_request"
    __table_args__ = (
        CheckConstraint("status in ('pending','approved','rejected')", name="score_request_status"),
        Index(
            "score_request_one_pending",
            "barcode",
            unique=True,
            postgresql_where=text("status = 'pending'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(Text, index=True)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    status: Mapped[str] = mapped_column(Text, server_default="pending", default="pending")
    note: Mapped[str] = mapped_column(Text, server_default="", default="")
    client_hash: Mapped[str] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)
    review_note: Mapped[str | None] = mapped_column(Text)


class AllergenCheck(Base):
    """A web check of one product's allergens, asked for by a shopper. It never changes our data:
    the result is shown as unreviewed until the owner approves (reviewed) or rejects it."""

    __tablename__ = "allergen_check"
    __table_args__ = (
        CheckConstraint(
            "status in ('running','done','failed','reviewed','rejected')", name="allergen_check_status"
        ),
        Index(
            "allergen_check_one_running",
            "barcode",
            func.coalesce(text("scope"), ""),
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(Text, index=True)
    scope: Mapped[str | None] = mapped_column(Text)  # one allergen key, or None for all
    status: Mapped[str] = mapped_column(Text, server_default="running", default="running")
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(TZ)
    client_hash: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    result_json: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}", default=dict)
    disagrees: Mapped[bool] = mapped_column(server_default="false", default=False)
    searches: Mapped[int] = mapped_column(Integer, server_default="0", default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric, server_default="0", default=0)
    error: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)
    review_note: Mapped[str | None] = mapped_column(Text)


class SourceCheck(Base):
    """A web check of which source material a product's ingredients come from, asked for by a
    shopper. Its claims are product_ingredient_source rows (evidence 'web') reviewed one by one."""

    __tablename__ = "source_check"
    __table_args__ = (
        CheckConstraint("status in ('running','done','failed')", name="source_check_status"),
        Index(
            "source_check_one_running",
            "barcode",
            func.coalesce(text("scope"), 0),
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(Text, index=True)
    scope: Mapped[int | None] = mapped_column(Integer)  # one ingredient id, or None for all open
    # The ingredient ids it asked about; null on rows from before migration 0013 (old rule applies).
    covered: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    status: Mapped[str] = mapped_column(Text, server_default="running", default="running")
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(TZ)
    client_hash: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    flagged: Mapped[bool] = mapped_column(server_default="false", default=False)
    searches: Mapped[int] = mapped_column(Integer, server_default="0", default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric, server_default="0", default=0)
    error: Mapped[str | None] = mapped_column(Text)


class ProductIngredientSource(Base):
    """One claim of an ingredient's source material in one product: stated on its label (rewritten
    with every build of the product's result) or found by a web check. Only matched label claims
    narrow allergens; unmatched ones (a source the knowledge base doesn't list) are for the admin."""

    __tablename__ = "product_ingredient_source"
    __table_args__ = (
        CheckConstraint("evidence in ('label','web')", name="product_ingredient_source_evidence"),
        CheckConstraint(
            "status is null or status in ('unreviewed','reviewed','rejected')",
            name="product_ingredient_source_status",
        ),
        # A web claim always has its check and a review status; a label claim has neither.
        CheckConstraint(
            "(evidence = 'web' and check_id is not null and status is not null)"
            " or (evidence = 'label' and check_id is null and status is null)",
            name="product_ingredient_source_web_check",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(ForeignKey("product.barcode", ondelete="CASCADE"), index=True)
    ingredient_id: Mapped[int] = mapped_column(ForeignKey("ingredient.id", ondelete="CASCADE"), index=True)
    label_name: Mapped[str] = mapped_column(Text)  # the ingredient's name as parsed from this label
    source_material: Mapped[str] = mapped_column(Text)
    matched: Mapped[bool] = mapped_column(server_default="true", default=True)
    evidence: Mapped[str] = mapped_column(Text)  # label or web
    quote: Mapped[str | None] = mapped_column(Text)  # label: the item's own note; web: the cited text
    url: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)  # web: unreviewed, reviewed or rejected
    check_id: Mapped[int | None] = mapped_column(ForeignKey("source_check.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)
    review_note: Mapped[str | None] = mapped_column(Text)


class OriginCheck(Base):
    """A web check of where a product is made and where its ingredients are grown, asked for by a
    shopper. Its claims are product_origin_claim rows reviewed one by one."""

    __tablename__ = "origin_check"
    __table_args__ = (
        CheckConstraint("status in ('running','done','failed')", name="origin_check_status"),
        Index(
            "origin_check_one_running",
            "barcode",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(Text, index=True)
    status: Mapped[str] = mapped_column(Text, server_default="running", default="running")
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(TZ)
    client_hash: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    flagged: Mapped[bool] = mapped_column(server_default="false", default=False)
    searches: Mapped[int] = mapped_column(Integer, server_default="0", default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric, server_default="0", default=0)
    error: Mapped[str | None] = mapped_column(Text)


class ProductOriginClaim(Base):
    """One web claim of where a product is made (ingredient_id null) or where one of its ingredients
    is grown, found by an origin check. Display only: never changes the result, score or allergens."""

    __tablename__ = "product_origin_claim"
    __table_args__ = (
        CheckConstraint("kind in ('grown','made')", name="product_origin_claim_kind"),
        CheckConstraint("status in ('unreviewed','reviewed','rejected')", name="product_origin_claim_status"),
        CheckConstraint("char_length(place_text) <= 80", name="product_origin_claim_place_text"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    barcode: Mapped[str] = mapped_column(ForeignKey("product.barcode", ondelete="CASCADE"), index=True)
    # Null when the claim is about the product itself.
    ingredient_id: Mapped[int | None] = mapped_column(ForeignKey("ingredient.id", ondelete="CASCADE"))
    label_name: Mapped[str | None] = mapped_column(Text)  # the ingredient's name on this label
    kind: Mapped[str] = mapped_column(Text)  # grown or made
    place_text: Mapped[str] = mapped_column(Text)  # the place as stated
    place_key: Mapped[str | None] = mapped_column(Text)  # gazetteer key, or null when it did not resolve
    quote: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)  # unreviewed, reviewed or rejected
    check_id: Mapped[int] = mapped_column(ForeignKey("origin_check.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(TZ, server_default=func.now())
    reviewed_at: Mapped[datetime | None] = mapped_column(TZ)
    review_note: Mapped[str | None] = mapped_column(Text)
