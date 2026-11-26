"""ingredient.allergens_possible (may-contain allergens) and ingredient.primary_function

Upgrade: rows whose source is unclear move their allergens to allergens_possible, so a v1
"may contain" (declared allergen, unclear source) stays "may contain"; every other row keeps its
allergens as definite. Downgrade: possible allergens are folded back into allergens (distinct union)
before the column is dropped, so a rollback never hides a "may contain".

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
    op.execute(
        "UPDATE ingredient SET allergens_possible = allergens, allergens = '{}' "
        "WHERE source_unclear AND cardinality(allergens) > 0"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE ingredient SET allergens = ARRAY("
        "SELECT DISTINCT a FROM unnest(allergens || allergens_possible) AS a ORDER BY a) "
        "WHERE cardinality(allergens_possible) > 0"
    )
    op.drop_column("ingredient", "primary_function")
    op.drop_column("ingredient", "allergens_possible")
