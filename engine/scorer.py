"""engine/scorer.py — scores a batch of leads with a trained pipeline.

Given the fitted pipeline and the leads' DataFrame, this:
  1. runs predict_proba → a 0..1 conversion probability per lead
  2. buckets each into hot / warm / cold
  3. attaches the SHAP drivers (engine/explainability.py)
  4. returns the leads ranked from hottest to coldest

Why quantile buckets (not fixed cutoffs like ">0.7 = hot"): the model is trained
with balanced weights, so its probabilities aren't calibrated to the real base
rate. What a sales manager actually wants is *relative* priority — "which leads do
I call first" — so we bucket by where each lead falls within this batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.explainability import DEFAULT_TOP_K, _jsonable, explain_batch

# A lead is hot if its score is in the top third of the batch, cold in the
# bottom third, warm in between.
HOT_QUANTILE = 0.66
COLD_QUANTILE = 0.33


def _labels_from_scores(scores: np.ndarray) -> list[str]:
    """Bucket scores into hot/warm/cold by their position within the batch."""
    if len(scores) == 0:
        return []
    hot_cut = float(np.quantile(scores, HOT_QUANTILE))
    cold_cut = float(np.quantile(scores, COLD_QUANTILE))
    labels = []
    for s in scores:
        if s >= hot_cut:
            labels.append("hot")
        elif s >= cold_cut:
            labels.append("warm")
        else:
            labels.append("cold")
    return labels


def _row_to_jsonable(row: pd.Series) -> dict:
    """The full original lead row, JSON-safe, so the dashboard can show identity
    (name, email) alongside the score — not just the feature columns."""
    return {str(k): _jsonable(v) for k, v in row.items()}


def score_leads(
    pipeline,
    df: pd.DataFrame,
    feature_columns: list[str],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """Score every row of df, ranked hottest first.

    Each result: {"lead_data", "score", "label", "top_drivers"}.
    `feature_columns` are the model's inputs (numeric + categorical, in order).
    """
    X = df[feature_columns]
    proba = pipeline.predict_proba(X)[:, 1]
    labels = _labels_from_scores(proba)
    drivers = explain_batch(pipeline, X, top_k=top_k)

    results = [
        {
            "lead_data": _row_to_jsonable(df.iloc[i]),
            "score": float(proba[i]),
            "label": labels[i],
            "top_drivers": drivers[i],
        }
        for i in range(len(df))
    ]
    results.sort(key=lambda r: r["score"], reverse=True)
    return results
