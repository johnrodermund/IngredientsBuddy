"""ingredient.allergens_possible (may-contain allergens) and ingredient.primary_function

Existing rows keep their allergens as definite: allergens_possible starts empty.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-25
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "ingredient",
        sa.Column("allergens_possible", ARRAY(sa.Text), server_default=sa.text("'{}'"), nullable=False),
    )
    op.add_column("ingredient", sa.Column("primary_function", sa.Text, nullable=True))


def downgrade() -> None:
    op.drop_column("ingredient", "primary_function")
    op.drop_column("ingredient", "allergens_possible")
