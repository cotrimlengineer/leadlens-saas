"""engine/whatif.py — simulação "E se?" sobre o modelo treinado.

Depois do treino, o cliente pode montar um cenário de lead (o valor de cada
característica) e ver na hora: o score previsto, a classificação hot/warm/cold
em relação aos leads do treino, os fatores SHAP do cenário e o quanto ele
difere do "lead típico" da base. É a resposta para "e se eu fizer / deixar de
fazer X?" sem precisar subir um CSV novo.

Campo deixado em branco vira NaN de propósito — é o "e se eu NÃO tiver essa
informação?": os imputers do pipeline preenchem, e o SHAP mostra o custo da
ausência.

Tudo aqui é puro (pipeline + DataFrame de treino entram como argumento), então
dá para testar sem banco e sem FastAPI. Labels amigáveis são preocupação da
camada de apresentação — o router anexa depois, como já faz com os drivers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.explainability import DEFAULT_TOP_K, explain_batch
from engine.scorer import COLD_QUANTILE, HOT_QUANTILE

# Máximo de opções num select de categoria. Acima disso a coluna provavelmente
# é texto livre e um select gigante só atrapalharia; mostramos as mais comuns.
MAX_CATEGORICAL_OPTIONS = 30


def _display_number(value):
    """Número amigável para formulário: 12.0 -> 12, 12.345 -> 12.35."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if float(value).is_integer():
        return int(value)
    return round(float(value), 2)


def build_feature_specs(
    df: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> list[dict]:
    """Descreve cada característica do modelo para montar o formulário.

    numeric     -> {"name", "kind": "numeric", "default" (mediana),
                    "minimum", "maximum"} — faixa vista no treino, como dica.
    categorical -> {"name", "kind": "categorical", "default" (moda),
                    "options"} — valores vistos no treino, mais comuns primeiro.
    """
    specs: list[dict] = []
    for col in numeric:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        empty = series.empty
        specs.append(
            {
                "name": col,
                "kind": "numeric",
                "default": None if empty else _display_number(float(series.median())),
                "minimum": None if empty else _display_number(float(series.min())),
                "maximum": None if empty else _display_number(float(series.max())),
            }
        )
    for col in categorical:
        counts = df[col].dropna().astype(str).value_counts()
        options = list(counts.index[:MAX_CATEGORICAL_OPTIONS])
        specs.append(
            {
                "name": col,
                "kind": "categorical",
                "default": options[0] if options else "",
                "options": options,
            }
        )
    return specs


def parse_scenario(
    form_values, df: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> tuple[dict, list[str]]:
    """Converte os valores (strings) do formulário num registro para o pipeline.

    Campo vazio vira NaN ("não tenho essa informação"). Números aceitam vírgula
    decimal ("12,5"). Categorias voltam ao valor ORIGINAL visto no treino (o
    form entrega string, mas o encoder pode ter sido treinado com int/bool);
    valores nunca vistos passam adiante — o OneHotEncoder(handle_unknown=
    "ignore") os codifica como zeros em vez de quebrar.

    Retorna (row, invalid) onde invalid lista os campos numéricos ilegíveis.
    """
    row: dict = {}
    invalid: list[str] = []

    for col in numeric:
        raw = str(form_values.get(col) or "").strip()
        if not raw:
            row[col] = np.nan
            continue
        try:
            row[col] = float(raw.replace(",", "."))
        except ValueError:
            invalid.append(col)
            row[col] = np.nan

    for col in categorical:
        raw = str(form_values.get(col) or "").strip()
        if not raw:
            row[col] = np.nan
            continue
        lookup = {str(v): v for v in df[col].dropna().unique()}
        row[col] = lookup.get(raw, raw)

    return row, invalid


def _typical_row(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """O "lead típico" da base: mediana das numéricas, moda das categóricas."""
    row: dict = {}
    for col in numeric:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        row[col] = float(series.median()) if not series.empty else np.nan
    for col in categorical:
        mode = df[col].dropna().mode()
        row[col] = mode.iloc[0] if not mode.empty else np.nan
    return row


def simulate(
    pipeline,
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    row: dict,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Pontua um cenário e o situa em relação aos leads do treino.

    Retorna:
      score / label     — pelos MESMOS cortes de quantil do scoring em lote,
                          calculados sobre os scores da base de treino;
      percentile        — % dos leads do treino com score menor ou igual;
      typical_score     — o score do "lead típico" (mediana/moda da base);
      delta_vs_typical  — quanto o cenário ganha/perde do típico;
      top_drivers       — SHAP do cenário ({feature, value, impact, direction}).
    """
    feature_columns = numeric + categorical
    train_scores = pipeline.predict_proba(df[feature_columns])[:, 1]
    hot_cut = float(np.quantile(train_scores, HOT_QUANTILE))
    cold_cut = float(np.quantile(train_scores, COLD_QUANTILE))

    typical = _typical_row(df, numeric, categorical)
    X = pd.DataFrame([row, typical], columns=feature_columns)
    scores = pipeline.predict_proba(X)[:, 1]
    score, typical_score = float(scores[0]), float(scores[1])

    if score >= hot_cut:
        label = "hot"
    elif score >= cold_cut:
        label = "warm"
    else:
        label = "cold"

    drivers = explain_batch(pipeline, X.iloc[[0]], top_k=top_k)[0]
    percentile = float((train_scores <= score).mean() * 100)

    return {
        "score": score,
        "label": label,
        "percentile": percentile,
        "typical_score": typical_score,
        "delta_vs_typical": score - typical_score,
        "top_drivers": drivers,
    }
