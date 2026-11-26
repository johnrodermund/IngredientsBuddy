"""ingredient.needs_review and ingredient.review_note (the seeding review list)

`ib seed` researches every name with two models; when they disagree the stored row gets
needs_review = true and a note saying how. Existing rows are not flagged. Downgrade drops both.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-26
"""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "ingredient",
        sa.Column("needs_review", sa.Boolean, server_default=sa.text("false"), nullable=False),
    )
    op.add_column("ingredient", sa.Column("review_note", sa.Text, nullable=True))


def downgrade() -> None:
    op.drop_column("ingredient", "review_note")
    op.drop_column("ingredient", "needs_review")
