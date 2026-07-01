"""Friendly display labels for a tenant's columns.

The customer's CSV columns usually have machine-ish names ("qtd_carros_vend").
On the mapping screen they can give each a friendly name ("Carros vendidos no
mês"), stored per-dataset in `column_labels`. Those labels are what show up in
the "por que esse score?" explanations and the charts — so the words the
customer reads are their own, in their own niche, with no LLM guessing involved.

Pure string helpers, no dependencies — safe to import anywhere.
"""
from __future__ import annotations

import re


def prettify(name: str) -> str:
    """Turn a raw column name into a sensible default label.

    "qtd_carros_vend" -> "Qtd Carros Vend"; "valorTotal" -> "Valor Total".
    Used to pre-fill the mapping form so the customer usually just confirms.
    """
    if not name:
        return ""
    # snake_case / kebab-case -> spaces, then split camelCase boundaries
    spaced = re.sub(r"[_\-]+", " ", str(name))
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", spaced)
    words = spaced.split()
    if not words:
        return str(name)
    # Capitalize the first letter of each word, leaving the rest as-is so
    # acronyms the customer typed (CEP, CNPJ) survive.
    return " ".join(w[:1].upper() + w[1:] for w in words)


def resolve_label(column_labels: dict | None, feature: str) -> str:
    """The friendly label for a feature, falling back to a prettified name.

    Robust to datasets saved before labels existed (column_labels is None) and
    to features that aren't in the map for any reason.
    """
    label = (column_labels or {}).get(feature)
    return label if label else prettify(feature)
