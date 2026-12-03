"""allergen_check table

A shopper can ask us to check a product's allergens on the web. Each check is a row here (at most one
running per product and scope); the result never changes our data and is shown as unreviewed until
the owner approves or rejects it.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "allergen_check",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("barcode", sa.Text, nullable=False, index=True),
        sa.Column("scope", sa.Text),
        sa.Column("status", sa.Text, server_default=sa.text("'running'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("client_hash", sa.Text, nullable=False),
        sa.Column("model", sa.Text),
        sa.Column("result_json", postgresql.JSONB, server_default=sa.text("'{}'"), nullable=False),
        sa.Column("disagrees", sa.Boolean, server_default=sa.text("false"), nullable=False),
        sa.Column("searches", sa.Integer, server_default=sa.text("0"), nullable=False),
        sa.Column("cost_usd", sa.Numeric, server_default=sa.text("0"), nullable=False),
        sa.Column("error", sa.Text),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("review_note", sa.Text),
        sa.CheckConstraint(
            "status in ('running','done','failed','reviewed','rejected')", name="allergen_check_status"
        ),
    )
    op.create_index(
        "allergen_check_one_running",
        "allergen_check",
        ["barcode", sa.text("coalesce(scope, '')")],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )


def downgrade() -> None:
    op.drop_table("allergen_check")
