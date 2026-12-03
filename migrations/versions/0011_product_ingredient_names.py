"""product.ingredient_names

Products with no barcode are keyed by an nb- id made from their cleaned ingredient names; the names are
stored too, so a later scan of a slightly different reading can be offered as a likely match.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("product", sa.Column("ingredient_names", postgresql.ARRAY(sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("product", "ingredient_names")
