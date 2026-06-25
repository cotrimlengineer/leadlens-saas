"""Tests for the scoring + explainability core (no DB).

We train a real pipeline (via engine.trainer.train_pipeline) and then score the
same rows, checking the ranking, the hot/warm/cold buckets, and the SHAP drivers.
"""
import numpy as np
import pandas as pd

from engine.explainability import explain_batch
from engine.scorer import _labels_from_scores, score_leads
from engine.trainer import train_pipeline

MAPPING = {
    "idade": "numeric",
    "renda": "numeric",
    "cidade": "categorical",
    "canal": "categorical",
    "email": "ignore",
    "converteu": "numeric",
}
TARGET = "converteu"
FEATURES = ["idade", "renda", "cidade", "canal"]


def _fake_dataset(n_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    renda = rng.normal(5000, 1500, n_rows)
    prob = 1 / (1 + np.exp(-(renda - 5000) / 1500))
    return pd.DataFrame(
        {
            "idade": rng.integers(18, 70, n_rows),
            "renda": renda,
            "cidade": rng.choice(["sp", "rj", "bh"], n_rows),
            "canal": rng.choice(["google", "instagram"], n_rows),
            "email": [f"lead{i}@x.com" for i in range(n_rows)],
            "converteu": (rng.random(n_rows) < prob * 0.6).astype(int),
        }
    )


def _trained():
    df = _fake_dataset()
    pipeline, _ = train_pipeline(df, MAPPING, TARGET)
    return pipeline, df


def test_labels_bucket_into_three():
    scores = np.linspace(0, 1, 99)
    labels = _labels_from_scores(scores)
    assert set(labels) == {"hot", "warm", "cold"}
    # monotonic: the highest score is hot, the lowest is cold
    assert labels[-1] == "hot"
    assert labels[0] == "cold"


def test_score_leads_ranks_and_labels():
    pipeline, df = _trained()
    results = score_leads(pipeline, df, FEATURES)

    assert len(results) == len(df)
    # ranked hottest first
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    # each result well-formed
    first = results[0]
    assert set(first) == {"lead_data", "score", "label", "top_drivers"}
    assert 0.0 <= first["score"] <= 1.0
    assert first["label"] in {"hot", "warm", "cold"}
    # lead_data keeps the identity column we marked "ignore"
    assert "email" in first["lead_data"]


def test_drivers_reference_original_columns():
    pipeline, df = _trained()
    drivers = explain_batch(pipeline, df[FEATURES], top_k=3)

    assert len(drivers) == len(df)
    for row in drivers:
        assert 1 <= len(row) <= 3
        for d in row:
            assert d["feature"] in FEATURES  # mapped back from one-hot to origin
            assert d["direction"] in {"aumenta", "reduz"}
            assert "value" in d
