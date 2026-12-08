"""origin_check and product_origin_claim tables

Where a product is made and where its ingredients are grown, as claimed by an on-demand web check
(one origin_check row per run, at most one running per product). Claims are display only: they never
change a product's result, score or allergens.

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-08
"""
import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "origin_check",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("barcode", sa.Text, nullable=False, index=True),
        sa.Column("status", sa.Text, server_default=sa.text("'running'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("client_hash", sa.Text, nullable=False),
        sa.Column("model", sa.Text),
        sa.Column("flagged", sa.Boolean, server_default=sa.text("false"), nullable=False),
        sa.Column("searches", sa.Integer, server_default=sa.text("0"), nullable=False),
        sa.Column("cost_usd", sa.Numeric, server_default=sa.text("0"), nullable=False),
        sa.Column("error", sa.Text),
        sa.CheckConstraint("status in ('running','done','failed')", name="origin_check_status"),
    )
    op.create_index(
        "origin_check_one_running",
        "origin_check",
        ["barcode"],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_table(
        "product_origin_claim",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "barcode",
            sa.Text,
            sa.ForeignKey("product.barcode", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("ingredient_id", sa.Integer, sa.ForeignKey("ingredient.id", ondelete="CASCADE")),
        sa.Column("label_name", sa.Text),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("place_text", sa.Text, nullable=False),
        sa.Column("place_key", sa.Text),
        sa.Column("quote", sa.Text),
        sa.Column("url", sa.Text),
        sa.Column("title", sa.Text),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column(
            "check_id",
            sa.Integer,
            sa.ForeignKey("origin_check.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("review_note", sa.Text),
        sa.CheckConstraint("kind in ('grown','made')", name="product_origin_claim_kind"),
        sa.CheckConstraint(
            "status in ('unreviewed','reviewed','rejected')", name="product_origin_claim_status"
        ),
        sa.CheckConstraint("char_length(place_text) <= 80", name="product_origin_claim_place_text"),
    )


def downgrade() -> None:
    op.drop_table("product_origin_claim")
    op.drop_table("origin_check")
