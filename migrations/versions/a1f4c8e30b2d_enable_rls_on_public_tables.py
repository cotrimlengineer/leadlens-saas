"""enable row level security on public tables

Revision ID: a1f4c8e30b2d
Revises: b7e2d4c9a1f8
Create Date: 2026-06-30

Segurança: o Supabase expõe automaticamente todas as tabelas do schema `public`
via a API REST pública (PostgREST), que aceita a chave anônima. Sem RLS, qualquer
um com a URL + anon key consegue ler dados sensíveis (e-mails em `tenants`,
`lead_data` em `scores` — dado pessoal, LGPD).

A aplicação NÃO usa essa API: conecta direto via SQLAlchemy como o dono das
tabelas (`postgres`), que ignora o RLS por padrão. Então ligar o RLS SEM criar
políticas bloqueia 100% do acesso pela API pública e não afeta a aplicação.

Se um dia a app passar a usar a anon/authenticated key (ex.: chamadas direto do
browser), aí sim será preciso adicionar políticas por tenant.
"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'a1f4c8e30b2d'
down_revision: Union[str, Sequence[str], None] = 'b7e2d4c9a1f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_TABLES = ('tenants', 'datasets', 'ml_models', 'scores')


def upgrade() -> None:
    """Upgrade schema."""
    for table in _TABLES:
        op.execute(f'ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;')


def downgrade() -> None:
    """Downgrade schema."""
    for table in _TABLES:
        op.execute(f'ALTER TABLE public.{table} DISABLE ROW LEVEL SECURITY;')
