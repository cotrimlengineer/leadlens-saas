"""Tests for engine/llm.py — Gemini com cache e fallback.

`_generate_text` is always patched (never the network): the autouse fixture in
conftest makes it raise, and tests that want LLM behavior re-patch it with a
fake. What matters: fallback in EVERY failure mode, cache working, and prompts
carrying no PII.
"""
import json

import pytest

import engine.llm as llm
from engine.recommendations import ACTIONS, Recommendation


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(llm, "_api_key", "chave-de-teste")
    yield


@pytest.fixture
def unconfigured(monkeypatch):
    monkeypatch.setattr(llm, "_api_key", "")
    yield


def _driver(label="Origem do lead", value="indicação", direction="aumenta", impact=0.3):
    return {"feature": "origem", "label": label, "value": value,
            "impact": impact, "direction": direction}


# --- smart_recommendation: fallback -----------------------------------------------

def test_without_key_falls_back_to_rules(unconfigured):
    rec = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert rec.action in ACTIONS["muito_quente"]


def test_generation_error_falls_back_to_rules(configured):
    # conftest's autouse patch makes _generate_text raise → rules take over.
    rec = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert isinstance(rec, Recommendation)
    assert rec.action in ACTIONS["muito_quente"]


def test_garbage_json_falls_back(configured, monkeypatch):
    monkeypatch.setattr(llm, "_generate_text", lambda *a, **k: "não sou json")
    rec = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert rec.action in ACTIONS["muito_quente"]


def test_empty_fields_fall_back(configured, monkeypatch):
    monkeypatch.setattr(llm, "_generate_text", lambda *a, **k: json.dumps({"acao": "", "motivo": ""}))
    rec = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert rec.action in ACTIONS["muito_quente"]


# --- smart_recommendation: happy path + cache --------------------------------------

def test_llm_answer_is_used_and_cached(configured, monkeypatch):
    calls = []

    def _fake(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps({"acao": "Ligue hoje e ofereça a proposta.",
                           "motivo": 'Porque "Origem do lead" veio de indicação.'})

    monkeypatch.setattr(llm, "_generate_text", _fake)

    first = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert first.action == "Ligue hoje e ofereça a proposta."
    assert first.tier == "muito_quente"
    assert first.tier_label == "muito quente"

    again = llm.smart_recommendation(score=0.9, label="hot", top_drivers=[_driver()])
    assert again == first
    assert len(calls) == 1  # segunda veio do cache

    # Lead diferente → chave diferente → nova chamada.
    llm.smart_recommendation(score=0.5, label="warm", top_drivers=[_driver(value="site")])
    assert len(calls) == 2


def test_prompt_has_drivers_but_no_internals(configured, monkeypatch):
    seen = {}

    def _fake(prompt, **kwargs):
        seen["prompt"] = prompt
        return json.dumps({"acao": "x", "motivo": "y"})

    monkeypatch.setattr(llm, "_generate_text", _fake)
    llm.smart_recommendation(
        score=0.9, label="hot",
        top_drivers=[_driver(label="Pediu demonstração", value="sim")],
    )
    prompt = seen["prompt"]
    assert "Pediu demonstração" in prompt   # nome amigável, valor da característica
    assert "sim" in prompt
    assert "0.3" not in prompt              # números de impacto SHAP nunca vão pro prompt


# --- portfolio_summary --------------------------------------------------------------

def test_summary_without_key_is_none(unconfigured):
    assert llm.portfolio_summary({"hot": 1, "warm": 1, "cold": 1}, [], 0.8, 3) is None


def test_summary_error_is_none(configured):
    # autouse patch raises → None, sem exceção vazando pro caller.
    assert llm.portfolio_summary({"hot": 1, "warm": 1, "cold": 1}, [], 0.8, 3) is None


def test_summary_uses_only_aggregates(configured, monkeypatch):
    seen = {}

    def _fake(prompt, **kwargs):
        seen["prompt"] = prompt
        return "Foque nos 12 leads quentes esta semana."

    monkeypatch.setattr(llm, "_generate_text", _fake)
    text = llm.portfolio_summary(
        {"hot": 12, "warm": 20, "cold": 28},
        [{"feature": "pediu_demo", "label": "Pediu demonstração", "importance": 0.21}],
        0.78,
        60,
    )
    assert text == "Foque nos 12 leads quentes esta semana."
    prompt = seen["prompt"]
    assert "12 quentes" in prompt
    assert "Pediu demonstração" in prompt
    assert "60 leads" in prompt
