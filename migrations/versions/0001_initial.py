"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-11-25
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TZ = sa.DateTime(timezone=True)
NOW = sa.text("now()")
EMPTY_ARRAY = sa.text("'{}'")


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "ingredient",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("canonical_name", sa.Text, nullable=False, unique=True),
        sa.Column("step", sa.SmallInteger),
        sa.Column("default_role", sa.Text),
        sa.Column("step_reason", sa.Text),
        sa.Column("description", sa.Text),
        sa.Column("source_materials", pg.ARRAY(sa.Text), nullable=False, server_default=EMPTY_ARRAY),
        sa.Column("allergens", pg.ARRAY(sa.Text), nullable=False, server_default=EMPTY_ARRAY),
        sa.Column("source_unclear", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("references", pg.JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("times_seen", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", TZ, nullable=False, server_default=NOW),
        sa.Column("updated_at", TZ, nullable=False, server_default=NOW),
        sa.Column("reviewed_at", TZ),
        sa.CheckConstraint("step between 1 and 5", name="ingredient_step_range"),
        sa.CheckConstraint("default_role in ('functional','cosmetic')", name="ingredient_role"),
        sa.CheckConstraint(
            "status in ('ai','reviewed','pending_research')", name="ingredient_status"
        ),
    )

    op.create_table(
        "ingredient_alias",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "ingredient_id",
            sa.Integer,
            sa.ForeignKey("ingredient.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.Text, nullable=False, unique=True),
        sa.Column("embedding", Vector(384)),
    )
    op.execute(
        "CREATE INDEX ingredient_alias_embedding_hnsw ON ingredient_alias "
        "USING hnsw (embedding vector_cosine_ops)"
    )

    op.create_table(
        "product",
        sa.Column("barcode", sa.Text, primary_key=True),
        sa.Column("name", sa.Text),
        sa.Column("brand", sa.Text),
        sa.Column("off_categories", pg.ARRAY(sa.Text), nullable=False, server_default=EMPTY_ARRAY),
        sa.Column("ingredients_text", sa.Text),
        sa.Column("nutriments", pg.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("serving_quantity", sa.Numeric),
        sa.Column("allergens_tags", pg.ARRAY(sa.Text), nullable=False, server_default=EMPTY_ARRAY),
        sa.Column("traces_tags", pg.ARRAY(sa.Text), nullable=False, server_default=EMPTY_ARRAY),
        sa.Column("nova_group", sa.SmallInteger),
        sa.Column("fetched_at", TZ, nullable=False, server_default=NOW),
        sa.Column("last_scanned_at", TZ),
        sa.Column("result", pg.JSONB),
        sa.Column("rules_version", sa.Text),
    )

    op.create_table(
        "product_ingredient",
        sa.Column(
            "barcode",
            sa.Text,
            sa.ForeignKey("product.barcode", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "ingredient_id",
            sa.Integer,
            sa.ForeignKey("ingredient.id", ondelete="CASCADE"),
            primary_key=True,
        ),
    )
    op.create_index("ix_product_ingredient_ingredient_id", "product_ingredient", ["ingredient_id"])

    op.create_table(
        "wanted_barcode",
        sa.Column("barcode", sa.Text, primary_key=True),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("first_seen", TZ, nullable=False, server_default=NOW),
        sa.Column("last_seen", TZ, nullable=False, server_default=NOW),
        sa.Column("times_requested", sa.Integer, nullable=False, server_default="1"),
        sa.CheckConstraint("reason in ('not_found','no_ingredients')", name="wanted_reason"),
    )

    op.create_table(
        "category_average",
        sa.Column("category_tag", sa.Text, primary_key=True),
        sa.Column("label", sa.Text, nullable=False),
        sa.Column("product_count", sa.Integer, nullable=False),
        sa.Column("stats", pg.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    )

    op.create_table(
        "ai_spend",
        sa.Column("day", sa.Date, primary_key=True),
        sa.Column("usd", sa.Numeric, nullable=False, server_default="0"),
    )


def downgrade() -> None:
    for table in (
        "ai_spend",
        "category_average",
        "wanted_barcode",
        "product_ingredient",
        "product",
        "ingredient_alias",
        "ingredient",
    ):
        op.drop_table(table)
    op.execute("DROP EXTENSION IF EXISTS vector")
