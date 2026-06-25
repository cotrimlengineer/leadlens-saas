"""Scoring routes — rank the tenant's leads with their active model.

Endpoints:
  - POST /scoring/run     : score the active model's leads, save, return results
  - GET  /scoring/leads   : next page of already-scored leads ("carregar mais")
  - GET  /scoring/status  : training progress for a dataset (HTMX polling)

We score the active model's own training dataset for now (the leads we already
have on disk). Scoring a freshly-uploaded CSV of new leads is a later step.
"""
from pathlib import Path

import joblib
from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.models import Dataset, MLModel, Score, Tenant
from engine.pipeline import split_features
from engine.scorer import score_leads
from engine.storage import PROJECT_ROOT, dataset_csv_path, load_dataset_csv

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/scoring", tags=["scoring"])

# Page size for the ranked list (we save all, render in chunks via "carregar mais").
PAGE_SIZE = 50
# How many global drivers to chart.
GLOBAL_DRIVERS_N = 8


def _error(request: Request, message: str, status_code: int = 400):
    return templates.TemplateResponse(
        "partials/_scores_table.html",
        {"request": request, "error": message},
        status_code=status_code,
    )


def _score_to_lead(s: Score) -> dict:
    """Shape a Score row the way the templates expect."""
    return {
        "lead_data": s.lead_data,
        "score": s.score,
        "label": s.label,
        "top_drivers": (s.top_drivers or {}).get("drivers", []),
    }


def _compute_global_drivers(results: list[dict], top_n: int = GLOBAL_DRIVERS_N) -> list[dict]:
    """Average |SHAP impact| per feature across all leads → 'what drives scores'.

    Built from the per-lead top drivers we already computed, so no extra ML work.
    """
    totals: dict[str, float] = {}
    for r in results:
        for d in r["top_drivers"]:
            totals[d["feature"]] = totals.get(d["feature"], 0.0) + abs(d["impact"])
    n = max(len(results), 1)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [{"feature": f, "importance": round(v / n, 4)} for f, v in ranked]


async def _active_model(db: AsyncSession, tenant_id) -> MLModel | None:
    """The tenant's single ready+active model (None if nothing trained yet)."""
    return (
        await db.execute(
            select(MLModel).where(
                MLModel.tenant_id == tenant_id,
                MLModel.is_active.is_(True),
                MLModel.status == "ready",
            )
        )
    ).scalar_one_or_none()


@router.post("/run")
async def run_scoring(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Score the tenant's leads with their active model and return the ranking."""
    model = await _active_model(db, tenant.id)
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

    artifact = PROJECT_ROOT / model.artifact_path
    if not artifact.exists():
        return _error(request, "O arquivo do modelo não está disponível. Treine o modelo novamente.")
    pipeline = await run_in_threadpool(joblib.load, artifact)

    csv_path = dataset_csv_path(tenant.id, dataset.id)
    try:
        df = await run_in_threadpool(load_dataset_csv, csv_path)
    except FileNotFoundError:
        return _error(request, "Os dados dos leads não estão mais salvos. Reenvie o CSV e treine de novo.")

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    results = await run_in_threadpool(score_leads, pipeline, df, numeric + categorical)

    global_drivers = _compute_global_drivers(results)

    # Replace any previous scoring for this model (idempotent) and stash the global
    # drivers on the model so the dashboard can chart them without recomputing.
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
    model.metrics = {**(model.metrics or {}), "global_drivers": global_drivers}
    await db.commit()

    counts = {label: sum(1 for r in results if r["label"] == label) for label in ("hot", "warm", "cold")}
    return templates.TemplateResponse(
        "partials/_scores_table.html",
        {
            "request": request,
            "leads": results[:PAGE_SIZE],
            "total": len(results),
            "counts": counts,
            "metrics": model.metrics,
            "global_drivers": global_drivers,
            "start_rank": 0,
            "next_offset": PAGE_SIZE,
            "has_more": len(results) > PAGE_SIZE,
        },
    )


@router.get("/leads")
async def more_leads(
    request: Request,
    offset: int = 0,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Return the next page of already-scored leads (the 'carregar mais' button)."""
    model = await _active_model(db, tenant.id)
    if model is None:
        return templates.TemplateResponse(
            "partials/_scores_rows.html",
            {"request": request, "leads": [], "has_more": False, "start_rank": offset},
        )

    total = (
        await db.execute(
            select(func.count())
            .select_from(Score)
            .where(Score.tenant_id == tenant.id, Score.model_id == model.id)
        )
    ).scalar_one()

    rows = (
        await db.execute(
            select(Score)
            .where(Score.tenant_id == tenant.id, Score.model_id == model.id)
            .order_by(Score.score.desc())
            .offset(offset)
            .limit(PAGE_SIZE)
        )
    ).scalars().all()

    return templates.TemplateResponse(
        "partials/_scores_rows.html",
        {
            "request": request,
            "leads": [_score_to_lead(s) for s in rows],
            "start_rank": offset,
            "next_offset": offset + PAGE_SIZE,
            "has_more": offset + PAGE_SIZE < total,
        },
    )


@router.get("/status")
async def training_status(
    request: Request,
    dataset_id: str,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """HTMX-polled training progress for one dataset's most recent model."""
    model = (
        await db.execute(
            select(MLModel)
            .where(MLModel.tenant_id == tenant.id, MLModel.dataset_id == dataset_id)
            .order_by(MLModel.trained_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    # No row yet → the background task is just starting; keep polling.
    status = model.status if model is not None else "training"
    return templates.TemplateResponse(
        "partials/_training_status.html",
        {"request": request, "status": status, "dataset_id": dataset_id},
    )
