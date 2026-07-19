"""Limites por plano (regra 4 do CLAUDE.md: limitar rows por plano).

Um lugar só para os números, para o dia em que a cobrança (Mercado Pago)
existir: o plano vem de `tenants.plan` (default "free") e os limites daqui.
Plano desconhecido ou ausente cai no free — fail-closed.
"""
from __future__ import annotations

PLAN_LIMITS: dict[str, dict[str, int]] = {
    # 5k leads por arquivo é generoso para validar e barato de treinar/SHAP;
    # 3 datasets bastam para "meu histórico + um teste + o demo".
    "free": {"max_rows": 5_000, "max_datasets": 3},
    "pro": {"max_rows": 50_000, "max_datasets": 20},
}


def limits_for(plan: str | None) -> dict[str, int]:
    """Os limites do plano, caindo no free para valor desconhecido/ausente."""
    return PLAN_LIMITS.get(plan or "free", PLAN_LIMITS["free"])
