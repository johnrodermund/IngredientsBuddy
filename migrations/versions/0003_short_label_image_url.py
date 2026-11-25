"""ingredient.short_label (plain-word job) and product.image_url (Open Food Facts front photo)

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-25
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("ingredient", sa.Column("short_label", sa.Text, nullable=True))
    op.add_column("product", sa.Column("image_url", sa.Text, nullable=True))


def downgrade() -> None:
    op.drop_column("product", "image_url")
    op.drop_column("ingredient", "short_label")
