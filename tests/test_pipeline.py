"""Tests for the dynamic ML pipeline (engine/pipeline.py).

These don't touch the database or the web app — they prove the pipeline can be
built straight from a tenant-style column_mapping, that it trains, and that it
survives an unseen category at scoring time (the handle_unknown="ignore" guard).
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from engine.pipeline import build_pipeline, split_features


def _fake_dataset(n_rows: int = 60) -> pd.DataFrame:
    """A tiny tenant-like CSV: numeric + categorical features, a target, junk."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "idade": rng.integers(18, 70, n_rows),
            "renda": rng.normal(5000, 1500, n_rows),
            "cidade": rng.choice(["sp", "rj", "bh"], n_rows),
            "canal": rng.choice(["google", "instagram"], n_rows),
            "email": [f"lead{i}@x.com" for i in range(n_rows)],  # ignored
            "converteu": rng.integers(0, 2, n_rows),             # target
        }
    )


# A mapping exactly like what step 2 saves to the database.
MAPPING = {
    "idade": "numeric",
    "renda": "numeric",
    "cidade": "categorical",
    "canal": "categorical",
    "email": "ignore",
    "converteu": "numeric",  # role is irrelevant; it's the target -> dropped
}
TARGET = "converteu"


def test_split_features_separates_and_drops_target_and_ignore():
    numeric, categorical = split_features(MAPPING, TARGET)
    assert numeric == ["idade", "renda"]
    assert categorical == ["cidade", "canal"]
    # target and ignore must never leak into the feature lists
    assert TARGET not in numeric + categorical
    assert "email" not in numeric + categorical


def test_split_features_raises_when_no_usable_columns():
    with pytest.raises(ValueError):
        split_features({"converteu": "numeric", "email": "ignore"}, TARGET)


def test_build_pipeline_returns_pipeline_with_classifier():
    pipe = build_pipeline(["idade"], ["cidade"])
    assert isinstance(pipe, Pipeline)
    assert "preprocessor" in pipe.named_steps
    assert "classifier" in pipe.named_steps


def test_pipeline_trains_and_predicts():
    df = _fake_dataset()
    numeric, categorical = split_features(MAPPING, TARGET)
    pipe = build_pipeline(numeric, categorical)

    X = df[numeric + categorical]
    y = df[TARGET]
    pipe.fit(X, y)

    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(df),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_unseen_category_does_not_break_scoring():
    """A city not present at training time must not crash prediction."""
    df = _fake_dataset()
    numeric, categorical = split_features(MAPPING, TARGET)
    pipe = build_pipeline(numeric, categorical)
    pipe.fit(df[numeric + categorical], df[TARGET])

    new_lead = pd.DataFrame(
        {"idade": [30], "renda": [4000.0], "cidade": ["curitiba"], "canal": ["tiktok"]}
    )
    proba = pipe.predict_proba(new_lead)[:, 1]
    assert 0 <= proba[0] <= 1


def test_numeric_only_and_categorical_only_pipelines_build():
    """Edge case: a tenant might map only numbers, or only categories."""
    assert isinstance(build_pipeline(["idade"], []), Pipeline)
    assert isinstance(build_pipeline([], ["cidade"]), Pipeline)
