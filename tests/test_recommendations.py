"""Tests for engine/recommendations.py — the "próxima ação" per lead.

Pure unit tests (no model, no DB): the recommender only looks at the score,
the hot/warm/cold label and the already-computed SHAP drivers.

Since the messages now have several variants per tier, the tests check
membership in the variant list (not one exact string), that the choice is
DETERMINISTIC per lead (recommendations aren't persisted — the text can't
change between renders), and that different leads actually get variety.
"""
from engine.recommendations import (
    ACTIONS,
    VERY_HOT_SCORE,
    Recommendation,
    recommend_action,
)


def _driver(label="Origem do lead", feature="origem_lead", value="indicação",
            impact=0.30, direction="aumenta") -> dict:
    return {"feature": feature, "label": label, "value": value,
            "impact": impact, "direction": direction}


# --- cada tier gera uma ação do conjunto certo -------------------------------

def test_hot_with_very_high_score_is_muito_quente():
    rec = recommend_action(score=0.92, label="hot", top_drivers=[_driver()])
    assert rec.tier == "muito_quente"
    assert rec.action in ACTIONS["muito_quente"]


def test_hot_below_threshold_is_quente():
    rec = recommend_action(score=VERY_HOT_SCORE - 0.05, label="hot", top_drivers=[_driver()])
    assert rec.tier == "quente"
    assert rec.action in ACTIONS["quente"]


def test_warm_is_medio():
    rec = recommend_action(score=0.5, label="warm", top_drivers=[_driver()])
    assert rec.tier == "medio"
    assert rec.action in ACTIONS["medio"]


def test_cold_is_frio():
    rec = recommend_action(score=0.1, label="cold", top_drivers=[_driver(direction="reduz", impact=-0.2)])
    assert rec.tier == "frio"
    assert rec.action in ACTIONS["frio"]


# --- determinismo e diversidade ----------------------------------------------

def test_same_lead_always_gets_same_message():
    kwargs = dict(score=0.91, label="hot", top_drivers=[_driver()])
    first = recommend_action(**kwargs)
    for _ in range(5):
        again = recommend_action(**kwargs)
        assert again.action == first.action
        assert again.reason == first.reason


def test_different_leads_get_varied_messages():
    # 40 leads quentes com scores/valores diferentes → mais de uma redação usada.
    actions = set()
    for i in range(40):
        rec = recommend_action(
            score=0.81 + i * 0.004,
            label="hot",
            top_drivers=[_driver(value=f"canal_{i}")],
        )
        actions.add(rec.action)
    assert len(actions) > 1


def test_actions_are_domain_neutral():
    # Nada de jargão de um nicho específico: o SaaS não sabe o que o cliente vende.
    for variants in ACTIONS.values():
        for text in variants:
            for banned in ("demo", "imóvel", "carro", "software", "plano", "assinatura"):
                assert banned not in text.lower(), f"termo de nicho em: {text}"


# --- o motivo usa os fatores reais, sem termo técnico ------------------------

def test_reason_uses_friendly_label_not_internals():
    rec = recommend_action(
        score=0.9,
        label="hot",
        top_drivers=[
            _driver(label="Origem do lead", feature="origem_lead", value="indicação", impact=0.4),
            _driver(label="Cargo", feature="cargo_contato", value="diretor", impact=0.3),
        ],
    )
    # cita os fatores pelo nome amigável e valor real
    assert "Origem do lead" in rec.reason
    assert "indicação" in rec.reason
    assert "Cargo" in rec.reason
    # nunca vaza nome interno de coluna, SHAP ou número de impacto
    assert "origem_lead" not in rec.reason
    assert "cargo_contato" not in rec.reason
    assert "shap" not in rec.reason.lower()
    assert "0.4" not in rec.reason and "0.3" not in rec.reason


def test_strong_missing_value_suggests_enriching():
    rec = recommend_action(
        score=0.2,
        label="cold",
        top_drivers=[
            _driver(label="Faturamento anual", feature="faturamento", value=None,
                    impact=-0.5, direction="reduz"),
            _driver(impact=0.1),
        ],
    )
    assert "ausência" in rec.reason
    assert "Faturamento anual" in rec.reason
    assert "enriquec" in rec.reason  # "enriquecer o cadastro" em todas as variantes


def test_medio_mentions_both_sides():
    rec = recommend_action(
        score=0.5,
        label="warm",
        top_drivers=[
            _driver(label="Segmento", value="varejo", impact=0.3),
            _driver(label="Tamanho da empresa", value="1-10", impact=-0.2, direction="reduz"),
        ],
    )
    assert "Segmento" in rec.reason
    assert "Tamanho da empresa" in rec.reason


def test_no_drivers_still_recommends():
    rec = recommend_action(score=0.9, label="hot", top_drivers=[])
    assert isinstance(rec, Recommendation)
    assert rec.action in ACTIONS["muito_quente"]
    assert rec.reason  # tem algum motivo genérico, não quebra


def test_drivers_without_labels_fall_back_to_feature():
    # datasets antigos, sem column_labels: o driver não tem "label"
    rec = recommend_action(
        score=0.9,
        label="hot",
        top_drivers=[{"feature": "renda", "value": 8000, "impact": 0.4, "direction": "aumenta"}],
    )
    assert "renda" in rec.reason
