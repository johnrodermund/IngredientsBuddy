"""source_check.covered: the ingredient ids a source check asked about

A check of "all" covers only the ingredients that were open when it started, so the rule "the latest
finished check that covered the ingredient" needs the list. Rows written before this column have
null and fall back to the old rule (the check's one ingredient, or every ingredient for "all").

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-08
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("source_check", sa.Column("covered", postgresql.ARRAY(sa.Integer()), nullable=True))


def downgrade() -> None:
    op.drop_column("source_check", "covered")
