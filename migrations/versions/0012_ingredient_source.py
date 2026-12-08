"""source_check and product_ingredient_source tables

Which source material an ingredient in a product comes from: stated on the label (rewritten on every
build of the product's result), or claimed by an on-demand web check (one source_check row per run,
at most one running per product and scope). Only matched label claims narrow allergens.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-08
"""
import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

# A web claim always has its check and a review status; a label claim has neither.
WEB_CHECK = (
    "(evidence = 'web' and check_id is not null and status is not null)"
    " or (evidence = 'label' and check_id is null and status is null)"
)


def upgrade() -> None:
    op.create_table(
        "source_check",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("barcode", sa.Text, nullable=False, index=True),
        sa.Column("scope", sa.Integer),
        sa.Column("status", sa.Text, server_default=sa.text("'running'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("client_hash", sa.Text, nullable=False),
        sa.Column("model", sa.Text),
        sa.Column("flagged", sa.Boolean, server_default=sa.text("false"), nullable=False),
        sa.Column("searches", sa.Integer, server_default=sa.text("0"), nullable=False),
        sa.Column("cost_usd", sa.Numeric, server_default=sa.text("0"), nullable=False),
        sa.Column("error", sa.Text),
        sa.CheckConstraint("status in ('running','done','failed')", name="source_check_status"),
    )
    op.create_index(
        "source_check_one_running",
        "source_check",
        ["barcode", sa.text("coalesce(scope, 0)")],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_table(
        "product_ingredient_source",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "barcode",
            sa.Text,
            sa.ForeignKey("product.barcode", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "ingredient_id",
            sa.Integer,
            sa.ForeignKey("ingredient.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("label_name", sa.Text, nullable=False),
        sa.Column("source_material", sa.Text, nullable=False),
        sa.Column("matched", sa.Boolean, server_default=sa.text("true"), nullable=False),
        sa.Column("evidence", sa.Text, nullable=False),
        sa.Column("quote", sa.Text),
        sa.Column("url", sa.Text),
        sa.Column("title", sa.Text),
        sa.Column("status", sa.Text),
        sa.Column("check_id", sa.Integer, sa.ForeignKey("source_check.id", ondelete="CASCADE")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("review_note", sa.Text),
        sa.CheckConstraint("evidence in ('label','web')", name="product_ingredient_source_evidence"),
        sa.CheckConstraint(
            "status is null or status in ('unreviewed','reviewed','rejected')",
            name="product_ingredient_source_status",
        ),
        sa.CheckConstraint(
            WEB_CHECK,
            name="product_ingredient_source_web_check",
        ),
    )


def downgrade() -> None:
    op.drop_table("product_ingredient_source")
    op.drop_table("source_check")
