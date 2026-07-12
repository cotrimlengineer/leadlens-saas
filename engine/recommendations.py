"""engine/recommendations.py — "Próxima Ação" comercial recomendada por lead.

Transforma o resultado do scoring (bucket hot/warm/cold + score + drivers SHAP)
em uma recomendação acionável em pt-BR: a AÇÃO vem do tier do lead, e o MOTIVO
usa os fatores reais que o modelo encontrou — sempre com o nome amigável da
coluna, nunca com SHAP value ou nome interno.

Tiers: o scoring produz três buckets (hot/warm/cold); aqui o hot é dividido em
dois para diferenciar a urgência — um hot com score muito alto vira "muito
quente" (contato imediato), os demais hot viram "quente" (ligar em 24h).

Preparado para o futuro: a interface é um Recommender com um método
`recommend(score, label, top_drivers) -> Recommendation`. Hoje o único
implementador é o RuleBasedRecommender (templates fixos); um LLMRecommender
(Gemini) pode substituí-lo trocando apenas o que `get_recommender()` retorna —
routers e templates não mudam.
"""
from __future__ import annotations

from dataclasses import dataclass

# Um lead "hot" com score acima disso é tratado como "muito quente".
VERY_HOT_SCORE = 0.80

# Quantos fatores positivos citar no motivo antes de ficar verborrágico.
_MAX_POSITIVES_IN_REASON = 2

# tier -> ação principal mostrada em destaque.
ACTIONS = {
    "muito_quente": "Entre em contato agora e já ofereça uma demonstração.",
    "quente": "Ligue para este lead nas próximas 24 horas.",
    "medio": "Envie um e-mail personalizado antes de ligar.",
    "frio": "Mantenha em nutrição com conteúdo e reavalie mais adiante.",
}

# tier -> fecho da frase de motivo (complementa "Como X pesa a favor, ...").
_CALL_TO_ACTION = {
    "muito_quente": "recomenda-se contato imediato",
    "quente": "vale ligar ainda nas próximas 24 horas",
    "medio": "um e-mail personalizado ajuda a preparar a conversa",
    "frio": "melhor nutrir com conteúdo e reavaliar mais adiante",
}

TIER_LABEL_PT = {
    "muito_quente": "muito quente",
    "quente": "quente",
    "medio": "médio",
    "frio": "frio",
}


@dataclass(frozen=True)
class Recommendation:
    tier: str        # muito_quente | quente | medio | frio
    tier_label: str  # versão legível do tier, em pt-BR
    action: str      # a ação principal
    reason: str      # o porquê, usando os fatores reais do lead


def _tier(score: float, label: str) -> str:
    if label == "hot":
        return "muito_quente" if score >= VERY_HOT_SCORE else "quente"
    if label == "warm":
        return "medio"
    return "frio"


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _format_value(value) -> str:
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _driver_name(driver: dict) -> str:
    # "label" é o nome amigável que o cliente deu à coluna; o feature cru só
    # aparece se o dataset for antigo e não tiver labels.
    return driver.get("label") or driver.get("feature") or "essa informação"


def _describe(driver: dict) -> str:
    name = _driver_name(driver)
    if _is_missing(driver.get("value")):
        return f'a ausência de "{name}"'
    return f'"{name}" ({_format_value(driver.get("value"))})'


def _join(parts: list[str]) -> str:
    if len(parts) <= 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " e " + parts[-1]


def _impact(driver: dict) -> float:
    return abs(driver.get("impact") or 0.0)


def _reason(tier: str, drivers: list[dict]) -> str:
    positives = sorted(
        (d for d in drivers if d.get("direction") == "aumenta"), key=_impact, reverse=True
    )
    negatives = sorted(
        (d for d in drivers if d.get("direction") == "reduz"), key=_impact, reverse=True
    )

    if not positives and not negatives:
        return f"Ainda não há fatores registrados para este lead — {_CALL_TO_ACTION[tier]}."

    top_pos = positives[0] if positives else None
    top_neg = negatives[0] if negatives else None
    neg_dominates = top_neg is not None and (top_pos is None or _impact(top_neg) >= _impact(top_pos))

    # Fator negativo forte por informação faltando: antes de abordar, vale
    # completar o cadastro — abordagem às cegas desperdiça o contato.
    if neg_dominates and _is_missing(top_neg.get("value")):
        return (
            f'A ausência de "{_driver_name(top_neg)}" reduz a chance de conversão — '
            "tente enriquecer o cadastro antes de abordar."
        )

    if tier in ("muito_quente", "quente"):
        if positives:
            cited = [_describe(d) for d in positives[:_MAX_POSITIVES_IN_REASON]]
            verb = "pesam" if len(cited) > 1 else "pesa"
            return f"Como {_join(cited)} {verb} a favor, {_CALL_TO_ACTION[tier]}."
        # Raro (top drivers todos negativos num lead quente), mas possível:
        # o lead ainda está entre os melhores da lista.
        return f"Este lead está entre os mais promissores da sua lista — {_CALL_TO_ACTION[tier]}."

    if tier == "medio":
        if top_pos and top_neg:
            return (
                f"Há pontos a favor — {_describe(top_pos)} — mas {_describe(top_neg)} "
                f"pesa contra; {_CALL_TO_ACTION['medio']}."
            )
        if top_pos:
            return f"Como {_describe(top_pos)} pesa a favor, {_CALL_TO_ACTION['medio']}."
        return f"Como {_describe(top_neg)} pesa contra, {_CALL_TO_ACTION['medio']}."

    # frio
    if top_neg:
        return f"O que mais afasta este lead é {_describe(top_neg)} — {_CALL_TO_ACTION['frio']}."
    return (
        f"Mesmo com {_describe(top_pos)} a favor, o conjunto ainda indica pouca chance — "
        f"{_CALL_TO_ACTION['frio']}."
    )


class RuleBasedRecommender:
    """Recomendações por regras fixas. Um futuro LLMRecommender implementa o
    mesmo método `recommend` e é plugado via get_recommender()."""

    def recommend(self, *, score: float, label: str, top_drivers: list[dict] | None) -> Recommendation:
        tier = _tier(score, label)
        return Recommendation(
            tier=tier,
            tier_label=TIER_LABEL_PT[tier],
            action=ACTIONS[tier],
            reason=_reason(tier, top_drivers or []),
        )


_DEFAULT_RECOMMENDER = RuleBasedRecommender()


def get_recommender() -> RuleBasedRecommender:
    """Ponto único de troca da estratégia de recomendação (regras hoje, LLM depois)."""
    return _DEFAULT_RECOMMENDER


def recommend_action(*, score: float, label: str, top_drivers: list[dict] | None) -> Recommendation:
    """Atalho: a recomendação de próxima ação para um lead já pontuado."""
    return get_recommender().recommend(score=score, label=label, top_drivers=top_drivers)
