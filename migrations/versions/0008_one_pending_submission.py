"""At most one pending label submission per barcode

A partial unique index, so two shoppers saving the same product at once can't both leave a pending
submission (the app refuses the second as "already added, waiting for review").

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-01
"""
import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "label_submission_one_pending",
        "label_submission",
        ["barcode"],
        unique=True,
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index("label_submission_one_pending", table_name="label_submission")
