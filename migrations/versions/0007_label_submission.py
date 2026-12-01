"""label_submission table; product.source gains 'user' and 'off+user'

Shoppers add unknown products from label photos (read by an AI model; photos are never stored).
Each saved submission is a row here; the product it fills keeps source 'user' (created by a
shopper) or 'off+user' (an OFF product without ingredients, filled by a shopper). Downgrade drops
the table and restores the three-value source check (failing if user rows still exist).

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-01
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "label_submission",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("barcode", sa.Text, nullable=False, index=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("status", sa.Text, server_default=sa.text("'pending'"), nullable=False),
        sa.Column("read_json", postgresql.JSONB, server_default=sa.text("'{}'"), nullable=False),
        sa.Column("saved_json", postgresql.JSONB, server_default=sa.text("'{}'"), nullable=False),
        sa.Column("client_hash", sa.Text, nullable=False),
        sa.Column("model", sa.Text, nullable=False),
        sa.Column("cost_usd", sa.Numeric, server_default=sa.text("0"), nullable=False),
        sa.Column("filled_fields", postgresql.ARRAY(sa.Text), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("review_note", sa.Text, nullable=True),
        sa.CheckConstraint(
            "status in ('pending','approved','rejected','superseded')", name="label_submission_status"
        ),
    )
    op.drop_constraint("product_source", "product", type_="check")
    op.create_check_constraint(
        "product_source", "product", "source in ('off','usda','off+usda','user','off+user')"
    )


def downgrade() -> None:
    op.drop_constraint("product_source", "product", type_="check")
    op.create_check_constraint("product_source", "product", "source in ('off','usda','off+usda')")
    op.drop_table("label_submission")
