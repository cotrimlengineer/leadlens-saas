"""engine/recommendations.py — "Próxima Ação" comercial recomendada por lead.

Transforma o resultado do scoring (bucket hot/warm/cold + score + drivers SHAP)
em uma recomendação acionável em pt-BR: a AÇÃO vem do tier do lead, e o MOTIVO
usa os fatores reais que o modelo encontrou — sempre com o nome amigável da
coluna, nunca com SHAP value ou nome interno.

Diversidade: cada tier tem VÁRIAS redações de ação e de motivo, todas neutras
de nicho (servem para carros, imóveis, SaaS, cursos…). A variante é escolhida
por um hash determinístico do próprio lead (score + fator principal), então:
  - a lista não fica robótica (leads diferentes leem frases diferentes);
  - o mesmo lead mostra SEMPRE a mesma frase em qualquer render/página —
    recomendações não são persistidas, sorteio aleatório mudaria o texto a
    cada "carregar mais".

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

import zlib
from dataclasses import dataclass

# Um lead "hot" com score acima disso é tratado como "muito quente".
VERY_HOT_SCORE = 0.80

# Quantos fatores positivos citar no motivo antes de ficar verborrágico.
_MAX_POSITIVES_IN_REASON = 2

# tier -> variantes da ação principal mostrada em destaque. Todas neutras de
# domínio: nada de "demo", "proposta de imóvel" etc. — o SaaS não sabe o que o
# cliente vende.
ACTIONS: dict[str, list[str]] = {
    "muito_quente": [
        "Entre em contato agora e já proponha o próximo passo — este lead está no ponto.",
        "Priorize este lead hoje: ligue ou chame no WhatsApp antes que ele esfrie.",
        "Coloque este lead no topo da fila e faça um contato direto ainda hoje.",
        "Aja agora: uma conversa pessoal hoje vale mais que qualquer e-mail amanhã.",
        "Reserve os próximos minutos livres para falar com este lead — é o mais perto de fechar.",
    ],
    "quente": [
        "Ligue para este lead nas próximas 24 horas.",
        "Reserve um horário até amanhã para uma conversa direta com este lead.",
        "Faça um contato pessoal em até 24 horas — telefone ou WhatsApp rendem mais que e-mail aqui.",
        "Agende uma conversa para hoje ou amanhã, enquanto o interesse está alto.",
        "Este lead merece resposta rápida: entre em contato até amanhã.",
    ],
    "medio": [
        "Envie uma mensagem personalizada antes de ligar.",
        "Aqueça este lead com um conteúdo útil e retome o contato em alguns dias.",
        "Comece com uma mensagem citando o que combina com o perfil dele, sem pressa de ligar.",
        "Inclua este lead na próxima rodada de follow-up — sem urgência, mas sem esquecer.",
        "Um toque leve funciona melhor aqui: e-mail ou mensagem antes de investir uma ligação.",
    ],
    "frio": [
        "Mantenha em nutrição com conteúdo e reavalie mais adiante.",
        "Deixe este lead na régua de nutrição e volte a avaliá-lo no próximo retreino.",
        "Não gaste ligação aqui por enquanto: um fluxo automático de mensagens dá conta.",
        "Guarde a energia do time para os quentes — este fica na lista de longo prazo.",
        "Acompanhe de longe: se o comportamento mudar, o próximo scoring mostra.",
    ],
}

# tier -> variantes do fecho da frase de motivo (complementa "Como X pesa a favor, ...").
_CALL_TO_ACTION: dict[str, list[str]] = {
    "muito_quente": [
        "recomenda-se contato imediato",
        "vale falar com ele hoje mesmo",
        "o momento de agir é agora",
    ],
    "quente": [
        "vale ligar ainda nas próximas 24 horas",
        "um contato rápido tem boa chance de converter",
        "priorize-o na agenda de amanhã",
    ],
    "medio": [
        "uma mensagem personalizada ajuda a preparar a conversa",
        "vale aquecer antes de investir uma ligação",
        "um contato leve mantém a porta aberta",
    ],
    "frio": [
        "melhor nutrir com conteúdo e reavaliar mais adiante",
        "deixe a nutrição automática trabalhar por você",
        "reavalie quando surgirem novos sinais",
    ],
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


def _seed(score: float, drivers: list[dict]) -> int:
    """Hash estável do lead — mesmo lead, mesma frase; leads diferentes variam."""
    top = drivers[0] if drivers else {}
    key = f"{score:.6f}|{top.get('feature', '')}|{top.get('value', '')}"
    return zlib.crc32(key.encode("utf-8"))


def _pick(seed: int, salt: int, options: list[str]) -> str:
    """Escolha determinística de uma variante (salt separa ação de motivo)."""
    return options[(seed + salt) % len(options)]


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


def _reason(tier: str, drivers: list[dict], seed: int) -> str:
    cta = _pick(seed, 7, _CALL_TO_ACTION[tier])

    positives = sorted(
        (d for d in drivers if d.get("direction") == "aumenta"), key=_impact, reverse=True
    )
    negatives = sorted(
        (d for d in drivers if d.get("direction") == "reduz"), key=_impact, reverse=True
    )

    if not positives and not negatives:
        return _pick(seed, 11, [
            f"Ainda não há fatores registrados para este lead — {cta}.",
            f"O modelo ainda não tem fatores mapeados para este lead — {cta}.",
        ])

    top_pos = positives[0] if positives else None
    top_neg = negatives[0] if negatives else None
    neg_dominates = top_neg is not None and (top_pos is None or _impact(top_neg) >= _impact(top_pos))

    # Fator negativo forte por informação faltando: antes de abordar, vale
    # completar o cadastro — abordagem às cegas desperdiça o contato.
    if neg_dominates and _is_missing(top_neg.get("value")):
        name = _driver_name(top_neg)
        return _pick(seed, 11, [
            f'A ausência de "{name}" reduz a chance de conversão — '
            "tente enriquecer o cadastro antes de abordar.",
            f'A ausência de "{name}" é o que mais derruba o score — '
            "vale enriquecer o cadastro antes de gastar um contato.",
        ])

    if tier in ("muito_quente", "quente"):
        if positives:
            cited = [_describe(d) for d in positives[:_MAX_POSITIVES_IN_REASON]]
            fatores = _join(cited)
            plural = len(cited) > 1
            pesa = "pesam" if plural else "pesa"
            joga = "jogam" if plural else "joga"
            return _pick(seed, 11, [
                f"Como {fatores} {pesa} a favor, {cta}.",
                f"{fatores} {joga} muito a favor deste lead — {cta}.",
                f"O que puxa o score para cima: {fatores} — {cta}.",
            ])
        # Raro (top drivers todos negativos num lead quente), mas possível:
        # o lead ainda está entre os melhores da lista.
        return _pick(seed, 11, [
            f"Este lead está entre os mais promissores da sua lista — {cta}.",
            f"Mesmo sem um fator isolado de destaque, o conjunto coloca este lead entre os melhores — {cta}.",
        ])

    if tier == "medio":
        if top_pos and top_neg:
            return _pick(seed, 11, [
                f"Há pontos a favor — {_describe(top_pos)} — mas {_describe(top_neg)} "
                f"pesa contra; {cta}.",
                f"{_describe(top_pos)} conta a favor, porém {_describe(top_neg)} "
                f"segura o score; {cta}.",
            ])
        if top_pos:
            return _pick(seed, 11, [
                f"Como {_describe(top_pos)} pesa a favor, {cta}.",
                f"{_describe(top_pos)} é um bom sinal, mas ainda não o suficiente; {cta}.",
            ])
        return _pick(seed, 11, [
            f"Como {_describe(top_neg)} pesa contra, {cta}.",
            f"{_describe(top_neg)} está segurando o score; {cta}.",
        ])

    # frio
    if top_neg:
        return _pick(seed, 11, [
            f"O que mais afasta este lead é {_describe(top_neg)} — {cta}.",
            f"{_describe(top_neg)} é o principal freio aqui — {cta}.",
        ])
    return _pick(seed, 11, [
        f"Mesmo com {_describe(top_pos)} a favor, o conjunto ainda indica pouca chance — {cta}.",
        f"{_describe(top_pos)} até ajuda, mas o restante do perfil pesa contra — {cta}.",
    ])


class RuleBasedRecommender:
    """Recomendações por regras fixas (com variantes de redação). Um futuro
    LLMRecommender implementa o mesmo método `recommend` e é plugado via
    get_recommender()."""

    def recommend(self, *, score: float, label: str, top_drivers: list[dict] | None) -> Recommendation:
        tier = _tier(score, label)
        drivers = top_drivers or []
        seed = _seed(score, drivers)
        return Recommendation(
            tier=tier,
            tier_label=TIER_LABEL_PT[tier],
            action=_pick(seed, 0, ACTIONS[tier]),
            reason=_reason(tier, drivers, seed),
        )


_DEFAULT_RECOMMENDER = RuleBasedRecommender()


def get_recommender() -> RuleBasedRecommender:
    """Ponto único de troca da estratégia de recomendação (regras hoje, LLM depois)."""
    return _DEFAULT_RECOMMENDER


def recommend_action(*, score: float, label: str, top_drivers: list[dict] | None) -> Recommendation:
    """Atalho: a recomendação de próxima ação para um lead já pontuado."""
    return get_recommender().recommend(score=score, label=label, top_drivers=top_drivers)
