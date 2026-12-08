"""product.origins and product.manufacturing_places: Open Food Facts' place lists

Copied from Open Food Facts on each fetch for the source map. Nullable with no default: rows stored
before this column stay null until their next refresh.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-08
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("product", sa.Column("origins", postgresql.ARRAY(sa.Text()), nullable=True))
    op.add_column("product", sa.Column("manufacturing_places", postgresql.ARRAY(sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("product", "manufacturing_places")
    op.drop_column("product", "origins")
