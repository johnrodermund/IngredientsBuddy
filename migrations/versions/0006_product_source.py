"""product.source: where a product's data came from (off, usda or off+usda)

USDA FoodData Central is the second product source. Existing rows all came from Open Food Facts,
so the server default 'off' is right for them. Downgrade drops the column and its check.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-01
"""
import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "product",
        sa.Column("source", sa.Text, server_default=sa.text("'off'"), nullable=False),
    )
    op.create_check_constraint(
        "product_source", "product", "source in ('off','usda','off+usda')"
    )


def downgrade() -> None:
    op.drop_constraint("product_source", "product", type_="check")
    op.drop_column("product", "source")
