"""Tests for app/labels.py — the friendly-name helpers (pure, no DB)."""
from app.labels import prettify, resolve_label


def test_prettify_snake_case():
    assert prettify("qtd_carros_vend") == "Qtd Carros Vend"


def test_prettify_camel_case():
    assert prettify("valorTotal") == "Valor Total"


def test_prettify_preserves_acronyms():
    assert prettify("CEP") == "CEP"


def test_prettify_handles_empty():
    assert prettify("") == ""


def test_resolve_label_prefers_friendly_name():
    labels = {"carros_vendidos": "Carros vendidos no mês"}
    assert resolve_label(labels, "carros_vendidos") == "Carros vendidos no mês"


def test_resolve_label_falls_back_to_prettified():
    # missing from the map, or no map at all (old datasets) -> prettified column
    assert resolve_label({}, "carros_vendidos") == "Carros Vendidos"
    assert resolve_label(None, "carros_vendidos") == "Carros Vendidos"
