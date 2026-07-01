"""add identifier_column to datasets

Revision ID: b7e2d4c9a1f8
Revises: f3a9c1e7b2d4
Create Date: 2026-06-26

Which column identifies a lead in the ranking (e.g. "nome"/"email"). Used for
data minimization (LGPD art. 6, II): only this column is persisted per scored
lead, instead of the whole original row. Nullable — datasets without it show
leads by position.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7e2d4c9a1f8'
down_revision: Union[str, Sequence[str], None] = 'f3a9c1e7b2d4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('datasets', sa.Column('identifier_column', sa.String(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('datasets', 'identifier_column')
