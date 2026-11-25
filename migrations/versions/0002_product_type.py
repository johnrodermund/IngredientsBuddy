"""product.product_type (Open Food Facts product_type, to reject non-food)

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-25
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("product", sa.Column("product_type", sa.Text, nullable=True))


def downgrade() -> None:
    op.drop_column("product", "product_type")
