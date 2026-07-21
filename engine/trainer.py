"""engine/trainer.py — trains a model for a dataset and persists it.

Split in two layers so the ML core stays testable without a database:

  - train_pipeline(df, column_mapping, target_column): PURE. Builds the dynamic
    pipeline (passo 3), binarizes the target, trains with balanced sample
    weights, and returns (fitted_pipeline, metrics). No DB, no disk.

  - run_training(dataset_id): ORCHESTRATOR. Loads the Dataset row + its CSV,
    calls train_pipeline in a threadpool (sklearn is CPU-bound — don't block the
    event loop), saves the .joblib, and writes the MLModel row (activating it and
    deactivating the tenant's previous active model). Meant to be fired as a
    FastAPI BackgroundTask so the HTTP request returns immediately.

The app.* imports live INSIDE run_training on purpose: importing this module for
the pure ML tests must not spin up the database engine.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

import joblib
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from engine import object_store
from engine.pipeline import RANDOM_STATE, build_pipeline, split_features
from engine.storage import (
    dataset_csv_path,
    load_dataset_csv,
    model_artifact_path,
    to_relpath,
)

logger = logging.getLogger(__name__)

# How we read a (possibly textual) target column as "converted = yes".
# Anything not in this set is treated as "did not convert".
POSITIVE_TOKENS = {
    "1", "1.0", "sim", "s", "yes", "y", "true", "verdadeiro",
    "convertido", "converteu", "comprou", "fechou", "ganho", "won", "cliente",
}

TEST_SIZE = 0.2
# Below this many rows (or fewer than 2 of a class) a holdout split isn't
# meaningful — we train on everything and skip the validation metrics.
MIN_ROWS_FOR_HOLDOUT = 20


def _binarize_target(series: pd.Series) -> pd.Series:
    """Coerce the target column into 0/1.

    The customer's "converted" column can be 1/0, True/False, or "sim"/"não".
    We normalize all of those to integers so the classifier has a clean label.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        uniques = set(pd.unique(series.dropna()))
        if uniques <= {0, 1}:
            return series.astype(int)
        # Numeric but not already 0/1 (e.g. counts): treat any nonzero as positive.
        return (series != 0).astype(int)
    # Textual: match against the positive vocabulary, case-insensitively.
    return series.astype(str).str.strip().str.lower().isin(POSITIVE_TOKENS).astype(int)


def has_two_outcomes(series: pd.Series) -> bool:
    """True if the target column yields BOTH outcomes (converted / not) after
    binarization — i.e. a classifier can actually learn from it.

    Used for an early, friendly check at mapping time: a continuous column (a
    value, a count) or a constant column collapses to a single class and can't
    train a model. Catching it up front beats failing deep in the background.
    """
    return _binarize_target(series.dropna()).nunique() >= 2


def train_pipeline(
    df: pd.DataFrame,
    column_mapping: dict[str, str],
    target_column: str,
) -> tuple[object, dict]:
    """Train the dynamic pipeline on a DataFrame. Pure (no DB, no disk).

    Returns (fitted_pipeline, metrics). `metrics` always has roc_auc / pr_auc
    keys (possibly None when a holdout isn't possible) plus row counts.

    Raises ValueError (friendly, pt-BR) when the data can't train a model: target
    missing, mapped columns absent, or the target isn't binary.
    """
    if target_column not in df.columns:
        raise ValueError(f"A coluna de conversão '{target_column}' não está no arquivo.")

    numeric, categorical = split_features(column_mapping, target_column)
    features = numeric + categorical
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            "Algumas colunas do mapeamento não existem no arquivo: "
            + ", ".join(missing)
        )

    # Drop rows with no target — we can't learn from a lead whose outcome we don't know.
    data = df.dropna(subset=[target_column])
    y = _binarize_target(data[target_column])
    X = data[features]

    if y.nunique() < 2:
        raise ValueError(
            "A coluna de conversão precisa ter os dois resultados (converteu e não "
            "converteu) para o modelo aprender. Verifique se ela não está toda igual."
        )

    pipeline = build_pipeline(numeric, categorical)
    class_counts = y.value_counts()
    can_holdout = len(y) >= MIN_ROWS_FOR_HOLDOUT and class_counts.min() >= 2

    if can_holdout:
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
            )
        except ValueError:
            # stratify can fail on tiny minority classes — fall back to a plain split.
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
            )

        # balanced weights: rare class (usually the converters) gets weighted up,
        # so the model doesn't just learn to always predict "did not convert".
        weights = compute_sample_weight("balanced", y_tr)
        pipeline.fit(X_tr, y_tr, classifier__sample_weight=weights)
        proba = pipeline.predict_proba(X_te)[:, 1]

        if y_te.nunique() >= 2:
            metrics = {
                "roc_auc": float(roc_auc_score(y_te, proba)),
                "pr_auc": float(average_precision_score(y_te, proba)),
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
            }
        else:
            metrics = {
                "roc_auc": None,
                "pr_auc": None,
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "note": "Conjunto de teste ficou com uma só classe; métricas não calculadas.",
            }

        # Refit on ALL the data so the deployed model uses every row we have —
        # the holdout above was only to get an honest estimate of quality.
        pipeline.fit(X, y, classifier__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipeline.fit(X, y, classifier__sample_weight=compute_sample_weight("balanced", y))
        metrics = {
            "roc_auc": None,
            "pr_auc": None,
            "n_train": int(len(y)),
            "n_test": 0,
            "note": "Poucos dados para separar treino e teste; treinado em tudo, sem métricas de validação.",
        }

    return pipeline, metrics


def _dump_artifact(pipeline: object, path: Path) -> None:
    """Persist the fitted pipeline to disk and mirror it to durable storage.

    Runs in a threadpool. The Storage upload keeps the model alive across an
    ephemeral-disk wipe; scoring re-downloads it on a fresh container.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    object_store.upload(to_relpath(path), path.read_bytes())


async def run_training(dataset_id: uuid.UUID) -> None:
    """Background entrypoint: train + persist a model for one dataset.

    Creates the MLModel row up front with status='training' so the dashboard can
    poll and show progress, then flips it to 'ready' (and activates it) on success
    or 'failed' on error. Errors are logged, never raised — there's no HTTP request
    to return them to. The previous active model stays active until the new one is
    ready, so scoring keeps working during a retrain.
    """
    # Imported here (not at module top) so the pure ML tests don't boot the DB.
    from sqlalchemy import select, update

    from app.database import async_session
    from app.models import Dataset, MLModel

    async with async_session() as session:
        result = await session.execute(select(Dataset).where(Dataset.id == dataset_id))
        dataset = result.scalar_one_or_none()
        if dataset is None:
            logger.error("Treino abortado: dataset %s não encontrado.", dataset_id)
            return

        tenant_id = dataset.tenant_id
        model_id = uuid.uuid4()
        artifact = model_artifact_path(tenant_id, model_id)

        # Mark "training" before the heavy work so the UI has something to poll.
        model = MLModel(
            id=model_id,
            tenant_id=tenant_id,
            dataset_id=dataset_id,
            artifact_path=to_relpath(artifact),
            status="training",
            is_active=False,
        )
        session.add(model)
        await session.commit()

        try:
            csv_path = dataset_csv_path(tenant_id, dataset_id)
            try:
                df = await run_in_threadpool(load_dataset_csv, csv_path)
            except FileNotFoundError:
                logger.error(
                    "Treino falhou: CSV ausente para dataset %s em %s (disco efêmero?).",
                    dataset_id, csv_path,
                )
                model.status = "failed"
                await session.commit()
                return

            pipeline, metrics = await run_in_threadpool(
                train_pipeline, df, dataset.column_mapping, dataset.target_column
            )
            await run_in_threadpool(_dump_artifact, pipeline, artifact)

            # Success: this becomes the tenant's only active model.
            await session.execute(
                update(MLModel)
                .where(
                    MLModel.tenant_id == tenant_id,
                    MLModel.is_active.is_(True),
                    MLModel.id != model_id,
                )
                .values(is_active=False)
            )
            model.metrics = metrics
            model.status = "ready"
            model.is_active = True
            await session.commit()
            logger.info(
                "Treino concluído: model=%s tenant=%s métricas=%s",
                model_id, tenant_id, metrics,
            )
        except Exception:
            await session.rollback()
            # rollback discarded our in-session changes; re-mark as failed cleanly.
            await session.execute(
                update(MLModel).where(MLModel.id == model_id).values(status="failed")
            )
            await session.commit()
            logger.exception("Falha no treino do dataset %s.", dataset_id)
