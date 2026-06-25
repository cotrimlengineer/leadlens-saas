"""Tests for the pure ML core of the trainer (engine/trainer.py).

Only train_pipeline() is exercised here — it has no DB/disk dependency. The
run_training() orchestrator (sessions, joblib, MLModel writes) is covered later
with integration-style tests once we have DB fixtures.
"""
import numpy as np
import pandas as pd
import pytest

from engine.trainer import _binarize_target, train_pipeline

MAPPING = {
    "idade": "numeric",
    "renda": "numeric",
    "cidade": "categorical",
    "canal": "categorical",
    "email": "ignore",
    "converteu": "numeric",  # role ignored — it's the target
}
TARGET = "converteu"


def _fake_dataset(n_rows: int = 200, positive_rate: float = 0.3) -> pd.DataFrame:
    """A synthetic but learnable dataset: target depends a bit on the features."""
    rng = np.random.default_rng(0)
    idade = rng.integers(18, 70, n_rows)
    renda = rng.normal(5000, 1500, n_rows)
    # Make conversion correlate with renda so the model has signal to find.
    logits = (renda - 5000) / 1500
    prob = 1 / (1 + np.exp(-logits))
    converteu = (rng.random(n_rows) < (prob * positive_rate * 2)).astype(int)
    return pd.DataFrame(
        {
            "idade": idade,
            "renda": renda,
            "cidade": rng.choice(["sp", "rj", "bh"], n_rows),
            "canal": rng.choice(["google", "instagram"], n_rows),
            "email": [f"lead{i}@x.com" for i in range(n_rows)],
            "converteu": converteu,
        }
    )


def test_train_pipeline_returns_fitted_model_and_metrics():
    df = _fake_dataset()
    pipeline, metrics = train_pipeline(df, MAPPING, TARGET)

    # Model is usable.
    proba = pipeline.predict_proba(df[["idade", "renda", "cidade", "canal"]])[:, 1]
    assert proba.shape == (len(df),)

    # Metrics are present and in range.
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["n_train"] > 0 and metrics["n_test"] > 0


def test_textual_target_sim_nao_is_binarized():
    df = _fake_dataset()
    df["converteu"] = np.where(df["converteu"] == 1, "Sim", "Não")
    pipeline, metrics = train_pipeline(df, MAPPING, TARGET)
    assert metrics["roc_auc"] is not None  # trained fine despite text target


def test_single_class_target_raises_friendly_error():
    df = _fake_dataset()
    df["converteu"] = 0  # everyone the same -> nothing to learn
    with pytest.raises(ValueError, match="dois resultados"):
        train_pipeline(df, MAPPING, TARGET)


def test_missing_target_column_raises():
    df = _fake_dataset().drop(columns=["converteu"])
    with pytest.raises(ValueError, match="não está no arquivo"):
        train_pipeline(df, MAPPING, TARGET)


def test_small_dataset_trains_without_holdout_metrics():
    df = _fake_dataset(n_rows=8)
    # ensure both classes present in the tiny frame
    df.loc[df.index[:4], "converteu"] = 1
    df.loc[df.index[4:], "converteu"] = 0
    pipeline, metrics = train_pipeline(df, MAPPING, TARGET)
    assert metrics["roc_auc"] is None
    assert metrics["n_test"] == 0
    # still produces a usable model
    assert pipeline.predict_proba(df[["idade", "renda", "cidade", "canal"]]).shape[0] == len(df)


def test_binarize_handles_bool_numeric_and_text():
    assert _binarize_target(pd.Series([True, False, True])).tolist() == [1, 0, 1]
    assert _binarize_target(pd.Series([1, 0, 1])).tolist() == [1, 0, 1]
    assert _binarize_target(pd.Series(["sim", "não", "SIM"])).tolist() == [1, 0, 1]
