"""Scoring routes — rank the tenant's leads with their active model.

Flow: load the tenant's active model (.joblib) + the CSV it was trained on,
score every lead, classify hot/warm/cold, save into the `scores` table (replacing
any previous run for that model), and return the ranked table partial via HTMX.

We score the active model's own training dataset for now (the leads we already
have on disk). Scoring a freshly-uploaded CSV of new leads is a later step.
"""
from pathlib import Path

import joblib
from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.models import Dataset, MLModel, Score, Tenant
from engine.pipeline import split_features
from engine.scorer import score_leads
from engine.storage import PROJECT_ROOT, dataset_csv_path, load_dataset_csv

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/scoring", tags=["scoring"])

# How many ranked leads to render in the table (we save all, show the top slice).
DISPLAY_LIMIT = 50


def _error(request: Request, message: str, status_code: int = 400):
    return templates.TemplateResponse(
        "partials/_scores_table.html",
        {"request": request, "error": message},
        status_code=status_code,
    )


@router.post("/run")
async def run_scoring(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Score the tenant's leads with their active model and return the ranking."""
    # Active model (only one per tenant). None → nothing trained yet / still training.
    model = (
        await db.execute(
            select(MLModel).where(
                MLModel.tenant_id == tenant.id, MLModel.is_active.is_(True)
            )
        )
    ).scalar_one_or_none()
    if model is None:
        return _error(
            request,
            "Nenhum modelo ativo ainda. Treine um modelo (ou aguarde o treino terminar) "
            "antes de pontuar os leads.",
        )

    dataset = (
        await db.execute(
            select(Dataset).where(
                Dataset.id == model.dataset_id, Dataset.tenant_id == tenant.id
            )
        )
    ).scalar_one_or_none()
    if dataset is None:
        return _error(request, "Não encontrei o dataset deste modelo. Reenvie o CSV e treine de novo.")

    # Load the model artifact from disk (ephemeral disk → may be gone).
    artifact = PROJECT_ROOT / model.artifact_path
    if not artifact.exists():
        return _error(request, "O arquivo do modelo não está disponível. Treine o modelo novamente.")
    pipeline = await run_in_threadpool(joblib.load, artifact)

    # Load the leads CSV.
    csv_path = dataset_csv_path(tenant.id, dataset.id)
    try:
        df = await run_in_threadpool(load_dataset_csv, csv_path)
    except FileNotFoundError:
        return _error(request, "Os dados dos leads não estão mais salvos. Reenvie o CSV e treine de novo.")

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    feature_columns = numeric + categorical

    results = await run_in_threadpool(score_leads, pipeline, df, feature_columns)

    # Replace any previous scoring for this model so we don't pile up duplicates.
    await db.execute(
        delete(Score).where(Score.tenant_id == tenant.id, Score.model_id == model.id)
    )
    for r in results:
        db.add(
            Score(
                tenant_id=tenant.id,
                model_id=model.id,
                lead_data=r["lead_data"],
                score=r["score"],
                label=r["label"],
                top_drivers={"drivers": r["top_drivers"]},
            )
        )
    await db.commit()

    counts = {
        "hot": sum(1 for r in results if r["label"] == "hot"),
        "warm": sum(1 for r in results if r["label"] == "warm"),
        "cold": sum(1 for r in results if r["label"] == "cold"),
    }
    return templates.TemplateResponse(
        "partials/_scores_table.html",
        {
            "request": request,
            "leads": results[:DISPLAY_LIMIT],
            "total": len(results),
            "counts": counts,
            "metrics": model.metrics or {},
        },
    )
