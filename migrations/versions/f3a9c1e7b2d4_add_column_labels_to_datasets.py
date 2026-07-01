"""add column_labels to datasets

Revision ID: f3a9c1e7b2d4
Revises: 109fb61eb97e
Create Date: 2026-06-26

Adds a nullable JSONB column to hold the friendly per-column display names the
customer chooses on the mapping screen ({col_name: "Carros vendidos"}). It's
display-only — the ML engine never reads it — so it's nullable and existing
datasets keep working without a backfill.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'f3a9c1e7b2d4'
down_revision: Union[str, Sequence[str], None] = '109fb61eb97e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('datasets', sa.Column('column_labels', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('datasets', 'column_labels')
