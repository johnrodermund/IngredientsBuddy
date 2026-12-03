"""score_request table; product.food_override

A shopper can ask to score a product we call not food ("score it anyway"). Each request is a row
here, at most one pending per barcode. When the owner approves it, product.food_override is set and
the product is scored as food from then on.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "product",
        sa.Column("food_override", sa.Boolean, server_default=sa.text("false"), nullable=False),
    )
    op.create_table(
        "score_request",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("barcode", sa.Text, nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("status", sa.Text, server_default=sa.text("'pending'"), nullable=False),
        sa.Column("note", sa.Text, server_default=sa.text("''"), nullable=False),
        sa.Column("client_hash", sa.Text, nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("review_note", sa.Text),
        sa.CheckConstraint("status in ('pending','approved','rejected')", name="score_request_status"),
    )
    op.create_index(
        "score_request_one_pending",
        "score_request",
        ["barcode"],
        unique=True,
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_table("score_request")
    op.drop_column("product", "food_override")
