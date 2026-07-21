"""Scoring routes — rank the tenant's leads with their active model.

Endpoints:
  - POST /scoring/run     : score the active model's leads, save, return results
  - GET  /scoring/leads   : next page of already-scored leads ("carregar mais")
  - GET  /scoring/status  : training progress for a dataset (HTMX polling)

We score the active model's own training dataset for now (the leads we already
have on disk). Scoring a freshly-uploaded CSV of new leads is a later step.
"""
import csv
import io
import uuid
from pathlib import Path

import joblib
from fastapi import APIRouter, Depends, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.labels import resolve_label
from app.models import Dataset, MLModel, Score, Tenant
from app.plans import limits_for
from app.routers.datasets import MAX_FILE_BYTES, _read_csv
from engine.llm import portfolio_summary, smart_recommendation
from engine.pipeline import split_features
from engine.recommendations import recommend_action
from engine.scorer import score_leads
from engine.storage import (
    PROJECT_ROOT,
    dataset_csv_path,
    ensure_local_file,
    load_dataset_csv,
    new_leads_csv_path,
    save_new_leads_csv,
)
from engine.whatif import build_feature_specs, parse_scenario, simulate

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/scoring", tags=["scoring"])

# Page size for the ranked list (we save all, render in chunks via "carregar mais").
PAGE_SIZE = 50
# How many global drivers to chart.
GLOBAL_DRIVERS_N = 8
# Human labels for the buckets, used in the CSV export.
LABEL_PT = {"hot": "quente", "warm": "morno", "cold": "frio"}


class ScoringUnavailable(Exception):
    """Raised when we can't score (no active model, missing dataset/artifact/CSV).

    Carries a friendly pt-BR message the caller can show the user.
    """


def _error(request: Request, message: str, status_code: int = 400):
    return templates.TemplateResponse(
        request,
        "partials/_scores_table.html",
        {"error": message},
        status_code=status_code,
    )


def _score_to_lead(s: Score) -> dict:
    """Shape a Score row the way the templates expect."""
    drivers = (s.top_drivers or {}).get("drivers", [])
    return {
        "lead_data": s.lead_data,
        "score": s.score,
        "label": s.label,
        "top_drivers": drivers,
        "recommendation": recommend_action(score=s.score, label=s.label, top_drivers=drivers),
    }


def _attach_recommendations(results: list[dict]) -> None:
    """Add the 'próxima ação' to every scored lead (in place, render-only —
    recommendations are derived from score+drivers, never persisted)."""
    for r in results:
        r["recommendation"] = recommend_action(
            score=r["score"], label=r["label"], top_drivers=r["top_drivers"]
        )


def _compute_global_drivers(results: list[dict], top_n: int = GLOBAL_DRIVERS_N) -> list[dict]:
    """Average |SHAP impact| per feature across all leads → 'what drives scores'.

    Built from the per-lead top drivers we already computed, so no extra ML work.
    Carries each feature's friendly label (set on the per-lead drivers below) so
    the chart shows the customer's wording.
    """
    totals: dict[str, float] = {}
    label_of: dict[str, str] = {}
    for r in results:
        for d in r["top_drivers"]:
            totals[d["feature"]] = totals.get(d["feature"], 0.0) + abs(d["impact"])
            label_of[d["feature"]] = d.get("label", d["feature"])
    n = max(len(results), 1)
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [
        {"feature": f, "label": label_of.get(f, f), "importance": round(v / n, 4)}
        for f, v in ranked
    ]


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


async def _load_active_pipeline(db: AsyncSession, tenant: Tenant):
    """Load (model, dataset, pipeline) for the tenant's active model.

    The pieces needed to score ANY leads (training data or a fresh batch).
    Raises ScoringUnavailable (friendly message) when something's missing.
    """
    model = await _active_model(db, tenant.id)
    if model is None:
        raise ScoringUnavailable(
            "Nenhum modelo ativo ainda. Treine um modelo (ou aguarde o treino terminar) "
            "antes de pontuar os leads."
        )

    dataset = (
        await db.execute(
            select(Dataset).where(
                Dataset.id == model.dataset_id, Dataset.tenant_id == tenant.id
            )
        )
    ).scalar_one_or_none()
    if dataset is None:
        raise ScoringUnavailable("Não encontrei o dataset deste modelo. Reenvie o CSV e treine de novo.")

    artifact = PROJECT_ROOT / model.artifact_path
    # On a fresh container the local cache is empty — pull the artifact back from
    # durable storage before loading it.
    if not await run_in_threadpool(ensure_local_file, artifact):
        raise ScoringUnavailable("O arquivo do modelo não está disponível. Treine o modelo novamente.")
    pipeline = await run_in_threadpool(joblib.load, artifact)

    return model, dataset, pipeline


async def _load_scoring_inputs(db: AsyncSession, tenant: Tenant):
    """Load (model, dataset, pipeline, df) for scoring the model's OWN training data.

    Shared by /run and /export. Adds the training CSV to _load_active_pipeline.
    """
    model, dataset, pipeline = await _load_active_pipeline(db, tenant)
    csv_path = dataset_csv_path(tenant.id, dataset.id)
    try:
        df = await run_in_threadpool(load_dataset_csv, csv_path)
    except FileNotFoundError:
        raise ScoringUnavailable("Os dados dos leads não estão mais salvos. Reenvie o CSV e treine de novo.")
    return model, dataset, pipeline, df


def _missing_feature_columns(feature_columns: list[str], available) -> list[str]:
    """Feature columns the model needs that aren't in the uploaded file (in order)."""
    have = set(available)
    return [c for c in feature_columns if c not in have]


def _enrich_drivers(results: list[dict], column_labels: dict) -> None:
    """Attach the tenant's friendly column names to every driver (in place)."""
    for r in results:
        for d in r["top_drivers"]:
            d["label"] = resolve_label(column_labels, d["feature"])


def _excel_safe(value):
    """Neutralize CSV formula injection in cells we didn't generate ourselves.

    The export is made to be opened in Excel, and lead data ultimately comes from
    whoever filled the customer's capture form — a "name" like `=HYPERLINK(...)`
    or `=cmd|...` would execute as a formula. Prefixing a `'` makes Excel treat
    the cell as text (the standard OWASP mitigation).
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _results_to_csv(results: list[dict], column_labels: dict) -> str:
    """Render scored results as CSV text: original columns + score/class/reasons.

    Leads with a BOM (U+FEFF) so Brazilian Excel opens the accents correctly.
    """
    def reasons(drivers: list[dict]) -> str:
        return "; ".join(
            f"{resolve_label(column_labels, d['feature'])} ({d['direction']})" for d in drivers
        )

    buffer = io.StringIO()
    base_cols = list(results[0]["lead_data"].keys()) if results else []
    fieldnames = base_cols + ["score_%", "classificacao", "principais_fatores"]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    # Column names come from the customer's CSV too — escape the header row as well.
    csv.writer(buffer).writerow([_excel_safe(c) for c in fieldnames])
    for r in results:
        row = {k: _excel_safe(v) for k, v in r["lead_data"].items()}
        row["score_%"] = round(r["score"] * 100, 1)
        row["classificacao"] = LABEL_PT.get(r["label"], r["label"])
        row["principais_fatores"] = _excel_safe(reasons(r["top_drivers"]))
        writer.writerow(row)
    return chr(0xFEFF) + buffer.getvalue()


def _csv_response(content: str, filename: str) -> Response:
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


_XLSX_MEDIA = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _results_to_xlsx(results: list[dict], column_labels: dict) -> bytes:
    """Render scored results as a native .xlsx workbook.

    Same columns/order as the CSV export, but a real Excel file so the Brazilian
    Excel opens it already split into columns — sem adivinhação de separador ou
    encoding, que é o atrito comum ao abrir CSV lá.
    """
    from openpyxl import Workbook

    def reasons(drivers: list[dict]) -> str:
        return "; ".join(
            f"{resolve_label(column_labels, d['feature'])} ({d['direction']})" for d in drivers
        )

    base_cols = list(results[0]["lead_data"].keys()) if results else []
    fieldnames = base_cols + ["score_%", "classificacao", "principais_fatores"]

    wb = Workbook()
    ws = wb.active
    ws.title = "Leads pontuados"
    # Header names come from the customer's CSV too — escape them like the CSV path.
    ws.append([_excel_safe(c) for c in fieldnames])
    for r in results:
        lead = {k: _excel_safe(v) for k, v in r["lead_data"].items()}
        row = [lead.get(c, "") for c in base_cols]
        row.append(round(r["score"] * 100, 1))
        row.append(LABEL_PT.get(r["label"], r["label"]))
        row.append(_excel_safe(reasons(r["top_drivers"])))
        ws.append(row)
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _xlsx_response(content: bytes, filename: str) -> Response:
    return Response(
        content=content,
        media_type=_XLSX_MEDIA,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _missing_columns_message(missing: list[str]) -> str:
    """Friendly pt-BR error when an uploaded new-leads CSV lacks model columns."""
    faltou = ", ".join(missing)
    return (
        f"O arquivo não tem todas as colunas que o modelo usa para pontuar. "
        f"Faltou: {faltou}. O CSV de leads novos precisa ter as mesmas colunas de "
        "características do treino (com os mesmos nomes) — só não precisa da coluna "
        "de conversão. Confira o cabeçalho e tente de novo."
    )


def _new_leads_response(
    request: Request,
    *,
    error: str | None = None,
    leads: list[dict] | None = None,
    total: int = 0,
    counts: dict | None = None,
    batch_id: str | None = None,
    preview_truncated: bool = False,
    status_code: int = 200,
):
    """Render the new-leads screen (form on top, optional error/results below)."""
    return templates.TemplateResponse(
        request,
        "partials/_new_leads.html",
        {
            "error": error,
            "leads": leads,
            "total": total,
            "counts": counts or {"hot": 0, "warm": 0, "cold": 0},
            "batch_id": batch_id,
            "preview_truncated": preview_truncated,
            "page_size": PAGE_SIZE,
        },
        status_code=status_code,
    )


@router.post("/run")
async def run_scoring(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Score the tenant's leads with their active model and return the ranking."""
    try:
        model, dataset, pipeline, df = await _load_scoring_inputs(db, tenant)
    except ScoringUnavailable as exc:
        return _error(request, str(exc))

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    results = await run_in_threadpool(score_leads, pipeline, df, numeric + categorical)

    # Attach each tenant's friendly column names to the drivers. The ML engine
    # works in raw column names; the customer-facing label is a display concern,
    # so we resolve it here and stash it on every driver before saving.
    column_labels = dataset.column_labels or {}
    # Data minimization (LGPD): the scorer returns the whole original row for
    # identity, but we only persist the chosen identifier column (or nothing) —
    # we don't want to keep a second copy of every lead's full PII in the DB.
    identifier = dataset.identifier_column
    for r in results:
        for d in r["top_drivers"]:
            d["label"] = resolve_label(column_labels, d["feature"])
        if identifier and identifier in r["lead_data"]:
            r["lead_data"] = {identifier: r["lead_data"][identifier]}
        else:
            r["lead_data"] = {}
    _attach_recommendations(results)

    global_drivers = _compute_global_drivers(results)
    counts = {label: sum(1 for r in results if r["label"] == label) for label in ("hot", "warm", "cold")}

    # "Leitura da IA": UMA chamada ao Gemini por scoring, só com agregados (sem
    # PII). Persistida em metrics — recarregar a página não chama o LLM de novo.
    # Sem chave ou com falha vem None e o painel simplesmente não aparece.
    ai_summary = await run_in_threadpool(
        portfolio_summary,
        counts,
        global_drivers,
        (model.metrics or {}).get("roc_auc"),
        len(results),
    )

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
    model.metrics = {
        **(model.metrics or {}),
        "global_drivers": global_drivers,
        "ai_summary": ai_summary,
    }
    await db.commit()
    return templates.TemplateResponse(
        request,
        "partials/_scores_table.html",
        {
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
            request,
            "partials/_scores_rows.html",
            {"leads": [], "has_more": False, "start_rank": offset},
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
        request,
        "partials/_scores_rows.html",
        {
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
    # dataset_id chega como query string; um valor que não é UUID estouraria na
    # comparação com a coluna UUID (500). Valor inválido = ninguém treinando isso.
    try:
        did = uuid.UUID(dataset_id)
    except (TypeError, ValueError):
        return templates.TemplateResponse(
            request,
            "partials/_training_status.html",
            {"status": "failed", "dataset_id": ""},
        )

    model = (
        await db.execute(
            select(MLModel)
            .where(MLModel.tenant_id == tenant.id, MLModel.dataset_id == did)
            .order_by(MLModel.trained_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    # No row yet → the background task is just starting; keep polling.
    status = model.status if model is not None else "training"
    return templates.TemplateResponse(
        request,
        "partials/_training_status.html",
        {"status": status, "dataset_id": dataset_id},
    )


@router.get("/export")
async def export_scores(
    formato: str = "csv",
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Download the ranked leads as CSV or Excel: original columns + score + class + reasons.

    Built fresh from the source CSV the customer uploaded (which they own) plus the
    active model, so the export is complete and actionable — even though we only
    keep a minimized copy of each lead in the database. Nothing new is persisted.
    """
    try:
        model, dataset, pipeline, df = await _load_scoring_inputs(db, tenant)
    except ScoringUnavailable:
        # The download buttons only show when scoring is available; if state
        # changed meanwhile, just send them back to the dashboard.
        return RedirectResponse(url="/dashboard", status_code=303)

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    results = await run_in_threadpool(score_leads, pipeline, df, numeric + categorical)
    labels = dataset.column_labels or {}
    if formato == "xlsx":
        content = await run_in_threadpool(_results_to_xlsx, results, labels)
        return _xlsx_response(content, "leads_pontuados.xlsx")
    return _csv_response(_results_to_csv(results, labels), "leads_pontuados.csv")


# --- Scoring a fresh batch of NEW leads (no conversion column) ----------------
#
# Different flow from /run: there the customer ranks the very leads the model
# trained on; here they upload a brand-new CSV of leads they haven't contacted,
# we predict each one's chance, and they download the result. We DON'T persist
# these scores in the database (they're a one-off prediction, not the dataset
# ranking) — only the uploaded CSV is saved to disk so /export can re-score it.


@router.get("/novos")
async def new_leads_page(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Page where the customer uploads a CSV of new leads to be scored."""
    model = await _active_model(db, tenant.id)
    return templates.TemplateResponse(
        request, "pontuar_novos.html", {"tenant": tenant, "has_model": model is not None}
    )


@router.post("/novos")
async def score_new_leads(
    request: Request,
    file: UploadFile | None = None,
    consent: str | None = Form(default=None),
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Score an uploaded batch of new leads and show the ranking + a download.

    The file must contain the model's feature columns (same names as training),
    but NOT the conversion column — that's exactly what we're predicting. Any
    problem comes back as a friendly message on the same screen.
    """
    try:
        model, dataset, pipeline = await _load_active_pipeline(db, tenant)
    except ScoringUnavailable as exc:
        return _new_leads_response(request, error=str(exc), status_code=400)

    # Same consent gate as the training upload — new leads are personal data too.
    if not consent:
        return _new_leads_response(
            request,
            error="Confirme a declaração sobre o tratamento dos dados antes de enviar o arquivo.",
            status_code=400,
        )

    if file is None or not file.filename:
        return _new_leads_response(
            request, error="Nenhum arquivo foi enviado. Escolha um CSV para continuar.", status_code=400
        )
    if not file.filename.lower().endswith(".csv"):
        return _new_leads_response(
            request,
            error="O arquivo precisa ser um CSV (.csv). Exporte sua planilha nesse formato e tente de novo.",
            status_code=400,
        )

    content = await file.read()
    if len(content) == 0:
        return _new_leads_response(
            request, error="O arquivo está vazio. Envie um CSV com seus leads.", status_code=400
        )
    if len(content) > MAX_FILE_BYTES:
        size_mb = len(content) / (1024 * 1024)
        return _new_leads_response(
            request,
            error=f"O arquivo tem {size_mb:.1f} MB e o limite é 10 MB. Reduza as linhas ou colunas e tente novamente.",
            status_code=400,
        )

    try:
        df = await run_in_threadpool(_read_csv, content)
    except ValueError as exc:
        return _new_leads_response(request, error=str(exc), status_code=400)

    if df.empty or len(df.columns) == 0:
        return _new_leads_response(
            request,
            error="Não encontrei nenhum dado no arquivo. Verifique se o CSV tem cabeçalho e linhas.",
            status_code=400,
        )

    # Mesmo limite de linhas por plano do upload de treino — pontuar também
    # custa (predict + SHAP em cada linha).
    max_rows = limits_for(getattr(tenant, "plan", None))["max_rows"]
    if len(df) > max_rows:
        return _new_leads_response(
            request,
            error=(
                f"Seu plano permite até {max_rows} leads por arquivo e este tem {len(df)}. "
                "Divida o CSV em partes menores e envie de novo."
            ),
            status_code=400,
        )

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    feature_columns = numeric + categorical
    missing = _missing_feature_columns(feature_columns, df.columns)
    if missing:
        return _new_leads_response(request, error=_missing_columns_message(missing), status_code=400)

    # Save the batch keyed by a fresh id so the download endpoint can re-score it.
    # Stays under uploads/{tenant}/novos so "apagar tudo" wipes it too (LGPD).
    batch_id = uuid.uuid4()
    await run_in_threadpool(save_new_leads_csv, tenant.id, batch_id, content)

    results = await run_in_threadpool(score_leads, pipeline, df, feature_columns)
    _enrich_drivers(results, dataset.column_labels or {})
    _attach_recommendations(results)
    counts = {label: sum(1 for r in results if r["label"] == label) for label in ("hot", "warm", "cold")}

    return _new_leads_response(
        request,
        leads=results[:PAGE_SIZE],
        total=len(results),
        counts=counts,
        batch_id=str(batch_id),
        preview_truncated=len(results) > PAGE_SIZE,
    )


@router.get("/novos/export")
async def export_new_leads(
    batch_id: str,
    formato: str = "csv",
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Download the scored new-leads batch as CSV or Excel (original columns + score/class/reasons).

    Re-scores from the saved batch CSV — the batch is namespaced by the logged-in
    tenant on disk, so a stray batch_id can never reach another tenant's file.
    """
    try:
        model, dataset, pipeline = await _load_active_pipeline(db, tenant)
    except ScoringUnavailable:
        return RedirectResponse(url="/scoring/novos", status_code=303)

    try:
        bid = uuid.UUID(batch_id)
    except (TypeError, ValueError):
        return RedirectResponse(url="/scoring/novos", status_code=303)

    path = new_leads_csv_path(tenant.id, bid)
    try:
        df = await run_in_threadpool(load_dataset_csv, path)
    except FileNotFoundError:
        return RedirectResponse(url="/scoring/novos", status_code=303)

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    feature_columns = numeric + categorical
    if _missing_feature_columns(feature_columns, df.columns):
        return RedirectResponse(url="/scoring/novos", status_code=303)

    results = await run_in_threadpool(score_leads, pipeline, df, feature_columns)
    labels = dataset.column_labels or {}
    if formato == "xlsx":
        content = await run_in_threadpool(_results_to_xlsx, results, labels)
        return _xlsx_response(content, "leads_novos_pontuados.xlsx")
    return _csv_response(_results_to_csv(results, labels), "leads_novos_pontuados.csv")


# --- Simulador "E se?" ---------------------------------------------------------
#
# Depois do treino, o cliente monta um cenário de lead no navegador (um valor
# por característica) e vê na hora o score, a classificação, os fatores SHAP e
# a comparação com o "lead típico" da base. Nada é persistido: é uma pergunta
# ao modelo ("e se o lead pedir orçamento? e se eu não souber o faturamento?"),
# não um lead real.


@router.get("/simulador")
async def whatif_page(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Página do simulador: formulário com as características do modelo ativo."""
    try:
        model, dataset, pipeline, df = await _load_scoring_inputs(db, tenant)
    except ScoringUnavailable as exc:
        return templates.TemplateResponse(
            request, "simulador.html", {"tenant": tenant, "specs": None, "unavailable": str(exc)}
        )

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    specs = await run_in_threadpool(build_feature_specs, df, numeric, categorical)
    column_labels = dataset.column_labels or {}
    for spec in specs:
        spec["label"] = resolve_label(column_labels, spec["name"])

    return templates.TemplateResponse(
        request, "simulador.html", {"tenant": tenant, "specs": specs, "unavailable": None}
    )


@router.post("/simulador")
async def whatif_run(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Pontua o cenário montado no formulário e devolve o resultado (HTMX)."""
    def _result_error(message: str):
        return templates.TemplateResponse(
            request, "partials/_whatif_result.html", {"error": message}, status_code=400
        )

    try:
        model, dataset, pipeline, df = await _load_scoring_inputs(db, tenant)
    except ScoringUnavailable as exc:
        return _result_error(str(exc))

    numeric, categorical = split_features(dataset.column_mapping, dataset.target_column)
    column_labels = dataset.column_labels or {}

    form = await request.form()
    row, invalid = parse_scenario(form, df, numeric, categorical)
    if invalid:
        campos = ", ".join(resolve_label(column_labels, c) for c in invalid)
        return _result_error(
            f"Não entendi o valor de: {campos}. Use apenas números (ex.: 1500 ou 12,5) "
            "ou deixe o campo vazio para simular sem essa informação."
        )

    result = await run_in_threadpool(simulate, pipeline, df, numeric, categorical, row)
    for d in result["top_drivers"]:
        d["label"] = resolve_label(column_labels, d["feature"])
    # Um lead só na tela → dá para usar o Gemini (com cache e fallback pras
    # regras). Threadpool porque a chamada HTTP é síncrona.
    result["recommendation"] = await run_in_threadpool(
        smart_recommendation,
        score=result["score"],
        label=result["label"],
        top_drivers=result["top_drivers"],
    )

    return templates.TemplateResponse(
        request, "partials/_whatif_result.html", {"r": result, "error": None}
    )
