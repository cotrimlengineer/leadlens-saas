"""engine/llm.py — Gemini como camada de linguagem natural (opcional).

Duas capacidades, ambas com fallback silencioso quando o Gemini não está
configurado, estoura o limite do free tier ou falha por qualquer motivo:

  - smart_recommendation(): a "próxima ação" de UM lead, escrita pelo Gemini.
    Usada só onde há um lead na tela (simulador) — nunca em listas, onde uma
    chamada por lead estouraria o free tier e travaria a página. Fallback:
    o RuleBasedRecommender de sempre. Cache em memória por assinatura do lead.

  - portfolio_summary(): leitura geral da carteira em UMA chamada por scoring
    (contagens + fatores globais). O caller persiste o texto em
    model.metrics["ai_summary"] — cache definitivo, recarregar a página não
    chama o Gemini de novo. Fallback: None (o painel simplesmente não aparece).

LGPD: nenhum prompt recebe PII. Vão apenas nomes amigáveis de colunas, valores
de CARACTERÍSTICAS (não a coluna identificadora), direções do SHAP e agregados.
No free tier o Google pode usar os dados enviados para melhorar produtos — por
isso essa regra é inegociável aqui.

O import do google.generativeai é lazy (como o shap): o pacote é pesado e só
é necessário se houver chave configurada.
"""
from __future__ import annotations

import json
import logging
import time
import zlib
from threading import Lock

from engine.recommendations import (
    TIER_LABEL_PT,
    Recommendation,
    _tier,
    recommend_action,
)

logger = logging.getLogger(__name__)

# Flash: a família com a cota gratuita mais generosa — suficiente para
# simulações sob demanda + 1 resumo por scoring.
MODEL_NAME = "gemini-2.5-flash"
REQUEST_TIMEOUT_S = 10

# Cache das recomendações do simulador: o mesmo cenário re-simulado não paga
# outra chamada. TTL longo de propósito — a resposta só depende do modelo do
# tenant, que muda no retreino (quando score/drivers mudam, a chave muda junto).
_CACHE_TTL_S = 24 * 3600
_CACHE_MAX = 4096

_api_key: str = ""
_cache: dict[int, tuple[float, Recommendation]] = {}
_cache_lock = Lock()


def configure_llm(api_key: str | None) -> None:
    """Chamado uma vez no startup da app com settings.gemini_api_key."""
    global _api_key
    _api_key = (api_key or "").strip()
    if _api_key:
        logger.info("Gemini configurado (modelo %s).", MODEL_NAME)
    else:
        logger.info("Gemini sem chave — recomendações seguem por regras.")


def is_configured() -> bool:
    return bool(_api_key)


def _generate_text(prompt: str, *, json_mode: bool, temperature: float) -> str:
    """Uma chamada síncrona ao Gemini (os callers usam threadpool). Isolada
    para os testes trocarem por um fake — nenhum teste toca a rede."""
    import google.generativeai as genai

    genai.configure(api_key=_api_key)
    model = genai.GenerativeModel(MODEL_NAME)
    config = {"temperature": temperature, "max_output_tokens": 300}
    if json_mode:
        config["response_mime_type"] = "application/json"
    response = model.generate_content(
        prompt,
        generation_config=config,
        request_options={"timeout": REQUEST_TIMEOUT_S},
    )
    return response.text


# --- Próxima ação de um lead (simulador) -----------------------------------------


def _format_value(value) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "não informado"
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _drivers_block(top_drivers: list[dict]) -> str:
    lines = []
    for d in top_drivers:
        name = d.get("label") or d.get("feature") or "característica"
        direction = "aumenta a chance" if d.get("direction") == "aumenta" else "reduz a chance"
        lines.append(f'- "{name}" = {_format_value(d.get("value"))} ({direction})')
    return "\n".join(lines) if lines else "- (sem fatores registrados)"


def _recommendation_prompt(tier_label: str, score: float, top_drivers: list[dict]) -> str:
    return (
        "Você escreve recomendações comerciais curtas, em português do Brasil, "
        "para um gerente de vendas que NÃO é técnico.\n\n"
        f"Um lead foi classificado como {tier_label} "
        f"(chance estimada de conversão: {round(score * 100)}%).\n"
        "Fatores que o modelo encontrou:\n"
        f"{_drivers_block(top_drivers)}\n\n"
        'Responda APENAS com JSON válido no formato {"acao": "...", "motivo": "..."}.\n'
        "Regras:\n"
        "- acao: frase imperativa e específica com a próxima ação comercial, "
        "até 140 caracteres, sem jargão técnico e sem citar porcentagens.\n"
        "- motivo: UMA frase explicando o porquê, citando os fatores pelo nome "
        "entre aspas. Nunca mencione SHAP, modelo, algoritmo ou números de impacto.\n"
        "- Não invente fatos sobre o lead além dos fatores listados."
    )


def _cache_key(score: float, label: str, top_drivers: list[dict]) -> int:
    sig = "|".join(
        f"{d.get('feature')}={d.get('value')}:{d.get('direction')}" for d in top_drivers
    )
    return zlib.crc32(f"{label}|{score:.4f}|{sig}".encode("utf-8"))


def _cache_get(key: int) -> Recommendation | None:
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None:
            return None
        expires_at, rec = hit
        if expires_at < time.monotonic():
            del _cache[key]
            return None
        return rec


def _cache_put(key: int, rec: Recommendation) -> None:
    with _cache_lock:
        if len(_cache) >= _CACHE_MAX:
            # Descarte simples dos mais antigos — é cache, não banco.
            for old in sorted(_cache, key=lambda k: _cache[k][0])[: _CACHE_MAX // 4]:
                del _cache[old]
        _cache[key] = (time.monotonic() + _CACHE_TTL_S, rec)


def smart_recommendation(
    *, score: float, label: str, top_drivers: list[dict] | None
) -> Recommendation:
    """Próxima ação escrita pelo Gemini, com cache; regras em QUALQUER falha."""
    drivers = top_drivers or []
    fallback = recommend_action(score=score, label=label, top_drivers=drivers)
    if not is_configured():
        return fallback

    key = _cache_key(score, label, drivers)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    tier = _tier(score, label)
    try:
        raw = _generate_text(
            _recommendation_prompt(TIER_LABEL_PT[tier], score, drivers),
            json_mode=True,
            temperature=0.7,
        )
        data = json.loads(raw)
        acao = str(data.get("acao") or "").strip()
        motivo = str(data.get("motivo") or "").strip()
        if not acao or not motivo:
            raise ValueError("resposta sem acao/motivo")
    except Exception:
        # 429 do free tier, timeout, JSON quebrado… o usuário nunca vê erro:
        # recebe a recomendação por regras, que já é boa.
        logger.warning("Gemini indisponível para recomendação; usando regras.", exc_info=True)
        return fallback

    rec = Recommendation(tier=tier, tier_label=TIER_LABEL_PT[tier], action=acao, reason=motivo)
    _cache_put(key, rec)
    return rec


# --- Leitura da carteira (1 chamada por scoring) ----------------------------------


def _summary_prompt(
    counts: dict, global_drivers: list[dict], roc_auc: float | None, total: int
) -> str:
    drivers = "\n".join(
        f"- {d.get('label') or d.get('feature')} (impacto médio {d.get('importance')})"
        for d in global_drivers[:6]
    ) or "- (sem fatores)"
    qualidade = f"{roc_auc:.2f}" if roc_auc is not None else "não medida"
    return (
        "Você é um consultor comercial brasileiro falando com um gerente de vendas "
        "que NÃO é técnico.\n\n"
        f"O ranking de leads dele acabou de ser gerado: {total} leads no total, "
        f"sendo {counts.get('hot', 0)} quentes, {counts.get('warm', 0)} mornos e "
        f"{counts.get('cold', 0)} frios.\n"
        "Características que mais influenciam a conversão (da mais forte para a mais fraca):\n"
        f"{drivers}\n"
        f"Qualidade estatística do modelo (ROC-AUC, 0.5=aleatório, 1.0=perfeito): {qualidade}\n\n"
        "Escreva um parágrafo único de 2 a 3 frases, em português do Brasil, dizendo "
        "o que esses padrões significam na prática e o que a equipe deve fazer esta "
        "semana. Direto, específico e sem jargão: não mencione SHAP, ROC, modelo ou "
        "algoritmo. Sem markdown, sem listas, sem saudação."
    )


def portfolio_summary(
    counts: dict, global_drivers: list[dict], roc_auc: float | None, total: int
) -> str | None:
    """A "Leitura da IA" do ranking — ou None (sem chave / falha), sem alarde."""
    if not is_configured():
        return None
    try:
        text = _generate_text(
            _summary_prompt(counts, global_drivers, roc_auc, total),
            json_mode=False,
            temperature=0.4,
        ).strip()
        return text or None
    except Exception:
        logger.warning("Gemini indisponível para o resumo da carteira.", exc_info=True)
        return None
