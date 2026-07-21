"""Dataset routes — CSV upload and column mapping.

Step 1 of the flow: the customer uploads a CSV. We *do not* train anything yet.
We just validate the file, read it with pandas, figure out which columns exist
and whether each is numeric or categorical, count the rows, and hand the user
the mapping screen so they can tell us what each column means.

Nothing is persisted to the database at this stage — we only read the file in
memory and render the mapping screen. The dataset row (with its column_mapping)
is saved later, once the user confirms the mapping.
"""
import io
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.labels import prettify
from app.models import Dataset, MLModel, Score, Tenant
from app.plans import limits_for
from engine.storage import (
    dataset_csv_available,
    dataset_csv_path,
    delete_dataset_csv,
    delete_model_artifact,
    delete_tenant_files,
    load_dataset_csv,
    save_dataset_csv,
    to_relpath,
)
from engine.trainer import has_two_outcomes, run_training

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/datasets", tags=["datasets"])

# Valid roles a column can be assigned in the mapping screen.
VALID_ROLES = {"numeric", "categorical", "ignore"}

# Limits — never trust user input (CLAUDE.md, regra 4).
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PREVIEW_ROWS = None  # we read the whole file to count rows; sampling comes later
# Below this many data rows there's nothing for a model to learn — block early
# with a clear message instead of training a useless model.
MIN_DATA_ROWS = 10

# --- Demo dataset (onboarding) -------------------------------------------------
# The bundled sample CSV lets a brand-new user see the whole product (ranking,
# SHAP, próxima ação, simulador) in ~30s without having a CSV of their own.
# Mapping/labels are predefined — the demo skips the mapping screen on purpose.
DEMO_SAMPLE_PATH = APP_DIR / "static" / "exemplo_leads.csv"
DEMO_FILENAME = "exemplo_leads.csv (demonstração)"
DEMO_TARGET = "fechou"
DEMO_IDENTIFIER = "nome"
DEMO_MAPPING = {
    "nome": "ignore",
    "email": "ignore",
    "origem": "categorical",
    "segmento": "categorical",
    "funcionarios": "numeric",
    "paginas_vistas": "numeric",
    "baixou_material": "categorical",
    "pediu_demo": "categorical",
    "dias_ate_resposta": "numeric",
    "fechou": "numeric",
}
DEMO_LABELS = {
    "nome": "Nome",
    "email": "E-mail",
    "origem": "Origem do lead",
    "segmento": "Segmento",
    "funcionarios": "Funcionários",
    "paginas_vistas": "Páginas vistas no site",
    "baixou_material": "Baixou material",
    "pediu_demo": "Pediu demonstração",
    "dias_ate_resposta": "Dias até responder",
    "fechou": "Fechou",
}


def _render_upload_error(request: Request, message: str, status_code: int = 400):
    """Re-render the upload form with a friendly error message.

    Returned into the same HTMX target as the form, so the user stays on the
    upload screen and just sees what went wrong.
    """
    return templates.TemplateResponse(
        request,
        "partials/_upload_form.html",
        {"error": message},
        status_code=status_code,
    )


def _read_csv(content: bytes) -> pd.DataFrame:
    """Read CSV bytes into a DataFrame, trying utf-8 then latin-1.

    Brazilian spreadsheets exported from Excel are very often latin-1 (ISO-8859-1),
    so we fall back to it before giving up. Raises ValueError with a friendly
    (pt-BR) message if the file can't be parsed at all.
    """
    last_error: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("O arquivo está vazio. Envie um CSV com pelo menos uma linha de dados.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                "Não consegui ler esse CSV. Verifique se as colunas estão separadas "
                "por vírgula e se não há linhas quebradas."
            ) from exc

    # Got here only if every encoding raised UnicodeDecodeError.
    raise ValueError(
        "Não reconheci a codificação do arquivo. Salve o CSV como UTF-8 e tente de novo."
    ) from last_error


def _detect_columns(df: pd.DataFrame) -> list[dict]:
    """Detect each column's name and whether it's numeric or categorical.

    Returns a list of dicts the mapping template can iterate over. Each carries a
    prettified default `label` so the friendly-name field starts pre-filled:
        [{"name": "idade", "type": "numeric", "label": "Idade"}]
    """
    columns = []
    for name in df.columns:
        if pd.api.types.is_numeric_dtype(df[name]):
            col_type = "numeric"
        else:
            col_type = "categorical"
        columns.append({"name": str(name), "type": col_type, "label": prettify(str(name))})
    return columns


@router.get("/upload")
async def upload_page(request: Request, tenant: Tenant = Depends(get_current_tenant)):
    """Show the upload screen (drop zone)."""
    return templates.TemplateResponse(request, "upload.html", {"tenant": tenant})


@router.post("/upload")
async def upload_csv(
    request: Request,
    file: UploadFile | None = None,
    consent: str | None = Form(default=None),
    tenant: Tenant = Depends(get_current_tenant),
):
    """Receive a CSV, validate it, detect columns, and return the mapping screen.

    Validations:
      - the data-handling consent was given (LGPD)
      - a file was actually sent
      - extension is .csv
      - size is under 10 MB
      - it parses as a CSV in utf-8 or latin-1

    On success returns the mapping partial (mapping.html) via HTMX.
    On any failure returns the upload form again with a friendly message.
    """
    # Consent is enforced in the browser too, but never trust the client (regra 4).
    if not consent:
        return _render_upload_error(
            request,
            "Confirme a declaração sobre o tratamento dos dados antes de enviar o arquivo.",
        )

    if file is None or not file.filename:
        return _render_upload_error(request, "Nenhum arquivo foi enviado. Escolha um CSV para continuar.")

    filename = file.filename
    if not filename.lower().endswith(".csv"):
        return _render_upload_error(
            request, "O arquivo precisa ser um CSV (.csv). Exporte sua planilha nesse formato e tente de novo."
        )

    content = await file.read()

    if len(content) == 0:
        return _render_upload_error(request, "O arquivo está vazio. Envie um CSV com seus leads.")

    if len(content) > MAX_FILE_BYTES:
        size_mb = len(content) / (1024 * 1024)
        return _render_upload_error(
            request,
            f"O arquivo tem {size_mb:.1f} MB e o limite é 10 MB. "
            "Reduza a quantidade de linhas ou colunas e tente novamente.",
        )

    try:
        df = _read_csv(content)
    except ValueError as exc:
        return _render_upload_error(request, str(exc))

    if df.empty or len(df.columns) == 0:
        return _render_upload_error(
            request, "Não encontrei nenhum dado no arquivo. Verifique se o CSV tem cabeçalho e linhas."
        )

    columns = _detect_columns(df)
    row_count = int(len(df))

    if row_count < MIN_DATA_ROWS:
        return _render_upload_error(
            request,
            f"O arquivo tem só {row_count} linha(s) de dados. Para o modelo aprender, "
            f"envie pelo menos {MIN_DATA_ROWS} leads — idealmente algumas centenas, com "
            "exemplos que converteram e que não converteram.",
        )

    # Limite por plano (regra 4 do CLAUDE.md): o tamanho em bytes já foi checado,
    # mas linhas é o que custa treino/SHAP — e é o que o plano contrata.
    max_rows = limits_for(getattr(tenant, "plan", None))["max_rows"]
    if row_count > max_rows:
        return _render_upload_error(
            request,
            f"Seu plano permite até {max_rows} leads por arquivo e este tem {row_count}. "
            "Reduza as linhas (por exemplo, os leads mais recentes) e tente de novo.",
        )

    # Persist the raw CSV now, keyed by a freshly-minted dataset_id. The actual
    # Dataset row is only created later (in /mapping), but we mint the id here so
    # the file is named by it and the two stay linked. If the user abandons the
    # mapping screen, we're left with an orphan file (cheap; cleaned up later).
    dataset_id = uuid.uuid4()
    save_dataset_csv(tenant.id, dataset_id, content)

    return templates.TemplateResponse(
        request,
        "mapping.html",
        {
            "dataset_id": str(dataset_id),
            "filename": filename,
            "row_count": row_count,
            "columns": columns,
        },
    )


def _parse_mapping_form(form) -> tuple[dict, dict, list[str]]:
    """Pull the per-column roles and friendly labels out of the mapping form.

    For each column i, the form sends a hidden `colname__i`, a select `role__i`,
    and a text `label__i`. An empty label falls back to a prettified column name.
    Returns (column_mapping, column_labels, ordered_column_names).
    """
    mapping: dict[str, str] = {}
    labels: dict[str, str] = {}
    columns: list[str] = []
    for key in form:
        if not key.startswith("colname__"):
            continue
        idx = key[len("colname__") :]
        col_name = (form.get(f"colname__{idx}") or "").strip()
        if not col_name:
            continue
        role = form.get(f"role__{idx}") or "ignore"
        if role not in VALID_ROLES:
            role = "ignore"
        label = (form.get(f"label__{idx}") or "").strip() or prettify(col_name)
        mapping[col_name] = role
        labels[col_name] = label
        columns.append(col_name)
    return mapping, labels, columns


@router.post("/mapping")
async def save_mapping(
    request: Request,
    background_tasks: BackgroundTasks,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Save the column mapping the user chose as a new dataset row.

    Doesn't train anything yet — it records, for THIS tenant, which columns are
    features (numeric/categorical) or ignored, and which column is the target.
    """
    form = await request.form()
    filename = (form.get("filename") or "").strip()
    target_column = (form.get("target_column") or "").strip()
    identifier_column = (form.get("identifier_column") or "").strip()
    row_count_raw = form.get("row_count")
    dataset_id_raw = (form.get("dataset_id") or "").strip()

    mapping, labels, columns = _parse_mapping_form(form)

    def _error(message: str):
        # Re-render the mapping screen preserving the user's choices.
        cols = [
            {"name": c, "type": mapping.get(c, "categorical"), "label": labels.get(c, "")}
            for c in columns
        ]
        return templates.TemplateResponse(
            request,
            "mapping.html",
            {
                "dataset_id": dataset_id_raw,
                "filename": filename,
                "row_count": row_count_raw or 0,
                "columns": cols,
                "target_column": target_column,
                "identifier_column": identifier_column,
                "error": message,
            },
            status_code=400,
        )

    # --- Validations (never trust the form) ---
    if not filename or not columns:
        return _error("Algo se perdeu no envio. Faça o upload do CSV novamente.")

    # dataset_id was minted in /upload and carried as a hidden field; the saved
    # CSV on disk is named by it. If it's missing/garbage, the link to the file
    # is broken — send them back to re-upload rather than save a row with no data.
    try:
        dataset_id = uuid.UUID(dataset_id_raw)
    except (TypeError, ValueError):
        return _error("Algo se perdeu no envio. Faça o upload do CSV novamente.")

    if not target_column or target_column not in mapping:
        return _error("Escolha qual coluna indica a conversão (o alvo do modelo).")

    features = [c for c, role in mapping.items() if role != "ignore" and c != target_column]
    if not features:
        return _error(
            "Selecione ao menos uma coluna como característica (número ou categoria), "
            "além da coluna de conversão."
        )

    try:
        row_count = int(row_count_raw) if row_count_raw else None
    except (TypeError, ValueError):
        row_count = None

    # Identifier is optional; ignore a stray value that isn't one of the columns.
    if identifier_column and identifier_column not in mapping:
        identifier_column = ""

    # Limite de datasets por plano — checado aqui (onde a linha nasce), não no
    # upload, para o usuário não perder o arquivo depois de já ter mapeado tudo
    # em um flow paralelo. Race de dois envios simultâneos é aceitável: o limite
    # é de produto, não de segurança.
    max_datasets = limits_for(getattr(tenant, "plan", None))["max_datasets"]
    n_datasets = (
        await db.execute(
            select(func.count()).select_from(Dataset).where(Dataset.tenant_id == tenant.id)
        )
    ).scalar_one()
    if n_datasets >= max_datasets:
        return _error(
            f"Seu plano permite até {max_datasets} datasets e você já tem {n_datasets}. "
            'Exclua um em "Meus dados" e tente de novo.'
        )

    # --- Early guardrail: the chosen target must actually have two outcomes.
    # A value/count column (e.g. ticket, horas) or a name column collapses to a
    # single class and would fail deep in the background trainer with a cryptic
    # message. We read the CSV we already saved on disk and check it HERE, so the
    # user sees a clear message on this screen and can just pick the right column. ---
    csv_path = dataset_csv_path(tenant.id, dataset_id)
    try:
        df = await run_in_threadpool(load_dataset_csv, csv_path)
    except FileNotFoundError:
        return _error("Não encontrei o arquivo enviado. Faça o upload do CSV novamente.")

    if target_column not in df.columns:
        return _error(f"A coluna de conversão '{target_column}' não está no arquivo. Reenvie o CSV.")

    if not await run_in_threadpool(has_two_outcomes, df[target_column]):
        return _error(
            f"A coluna '{target_column}' não serve como conversão: ela tem um resultado só. "
            "Escolha a coluna que indica se o lead virou cliente — a que tem dois valores, "
            "como 1/0 ou sim/não (ex.: 'fechou', 'converteu')."
        )

    # --- Persist. tenant_id comes from the logged-in tenant (isolation is sacred). ---
    # The Dataset id is the same one used to name the CSV saved in /upload, so the
    # trainer can later find the file from this row's id alone.
    dataset = Dataset(
        id=dataset_id,
        tenant_id=tenant.id,
        filename=filename,
        column_mapping=mapping,
        column_labels=labels,
        identifier_column=identifier_column or None,
        target_column=target_column,
        row_count=row_count,
        file_path=to_relpath(dataset_csv_path(tenant.id, dataset_id)),
    )
    db.add(dataset)
    # Commit now (not at request teardown) so the row is durable BEFORE the
    # background trainer — which opens its own session — tries to read it.
    await db.commit()

    # Kick off training without blocking the response. The trainer reads the CSV
    # from disk by dataset_id, trains, and writes the MLModel row on its own.
    background_tasks.add_task(run_training, dataset.id)

    # Post/Redirect/Get: a refresh after saving won't re-submit the form.
    # Pass the dataset id so the dashboard can poll THIS training's progress.
    return RedirectResponse(url=f"/dashboard?treinando={dataset.id}", status_code=303)


@router.post("/demo")
async def create_demo_dataset(
    background_tasks: BackgroundTasks,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Onboarding em 1 clique: treina um modelo com o CSV de exemplo embutido.

    Copia o sample para a pasta do tenant (mesmo caminho de um upload normal),
    salva o Dataset com mapeamento/labels pré-definidos e dispara o MESMO treino
    em background do fluxo real — a partir daqui nada é 'especial': dashboard,
    scoring, simulador e exclusão tratam o demo como um dataset qualquer.
    """
    if not DEMO_SAMPLE_PATH.exists():
        # Sample ausente do deploy: melhor voltar ao dashboard do que dar 500.
        return RedirectResponse(url="/dashboard", status_code=303)

    # Mesmo limite de datasets do fluxo normal — o demo também cria um.
    max_datasets = limits_for(getattr(tenant, "plan", None))["max_datasets"]
    n_datasets = (
        await db.execute(
            select(func.count()).select_from(Dataset).where(Dataset.tenant_id == tenant.id)
        )
    ).scalar_one()
    if n_datasets >= max_datasets:
        return RedirectResponse(url="/datasets?erro=limite-datasets", status_code=303)

    content = await run_in_threadpool(DEMO_SAMPLE_PATH.read_bytes)
    dataset_id = uuid.uuid4()
    await run_in_threadpool(save_dataset_csv, tenant.id, dataset_id, content)
    df = await run_in_threadpool(_read_csv, content)

    dataset = Dataset(
        id=dataset_id,
        tenant_id=tenant.id,
        filename=DEMO_FILENAME,
        column_mapping=DEMO_MAPPING,
        column_labels=DEMO_LABELS,
        identifier_column=DEMO_IDENTIFIER,
        target_column=DEMO_TARGET,
        row_count=int(len(df)),
        file_path=to_relpath(dataset_csv_path(tenant.id, dataset_id)),
    )
    db.add(dataset)
    # Commit before the background trainer (own session) reads the row.
    await db.commit()

    background_tasks.add_task(run_training, dataset.id)
    return RedirectResponse(url=f"/dashboard?treinando={dataset.id}", status_code=303)


@router.get("")
async def list_datasets(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """"Meus dados": todos os datasets do tenant + o último modelo de cada um.

    Daqui o cliente retreina (novo CSV não é preciso — usa o arquivo salvo) ou
    exclui um dataset inteiro (linhas + arquivos), sem precisar apagar tudo.
    """
    datasets = (
        await db.execute(
            select(Dataset)
            .where(Dataset.tenant_id == tenant.id)
            .order_by(Dataset.uploaded_at.desc())
        )
    ).scalars().all()

    models = (
        await db.execute(
            select(MLModel)
            .where(MLModel.tenant_id == tenant.id)
            .order_by(MLModel.trained_at.desc())
        )
    ).scalars().all()
    # Most recent model per dataset (list is already newest-first).
    latest: dict = {}
    for m in models:
        latest.setdefault(m.dataset_id, m)

    items = [
        {
            "dataset": d,
            "model": latest.get(d.id),
            "csv_disponivel": dataset_csv_available(tenant.id, d.id),
        }
        for d in datasets
    ]
    return templates.TemplateResponse(
        request,
        "datasets.html",
        {
            "tenant": tenant,
            "items": items,
            "erro": request.query_params.get("erro"),
            "apagado": request.query_params.get("apagado"),
        },
    )


@router.post("/{dataset_id}/retreinar")
async def retrain_dataset(
    dataset_id: str,
    background_tasks: BackgroundTasks,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Dispara um novo treino para um dataset já enviado (mesmo CSV salvo)."""
    try:
        did = uuid.UUID(dataset_id)
    except (TypeError, ValueError):
        return RedirectResponse(url="/datasets", status_code=303)

    dataset = (
        await db.execute(
            select(Dataset).where(Dataset.id == did, Dataset.tenant_id == tenant.id)
        )
    ).scalar_one_or_none()
    if dataset is None:
        return RedirectResponse(url="/datasets", status_code=303)

    # Ephemeral disk: the row can outlive its local file, but durable storage may
    # still have it. Fail here (friendly) only when it's gone everywhere.
    if not dataset_csv_available(tenant.id, did):
        return RedirectResponse(url="/datasets?erro=sem-arquivo", status_code=303)

    background_tasks.add_task(run_training, dataset.id)
    return RedirectResponse(url=f"/dashboard?treinando={dataset.id}", status_code=303)


@router.post("/{dataset_id}/excluir")
async def delete_dataset(
    dataset_id: str,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Exclui UM dataset: scores e modelos dele, a linha e os arquivos em disco.

    Tudo escopado por tenant_id (isolation é sagrado). Se o modelo ativo morava
    aqui, o tenant simplesmente volta ao estado 'sem modelo' — o dashboard já
    trata isso.
    """
    try:
        did = uuid.UUID(dataset_id)
    except (TypeError, ValueError):
        return RedirectResponse(url="/datasets", status_code=303)

    dataset = (
        await db.execute(
            select(Dataset).where(Dataset.id == did, Dataset.tenant_id == tenant.id)
        )
    ).scalar_one_or_none()
    if dataset is None:
        return RedirectResponse(url="/datasets", status_code=303)

    # Collect model ids BEFORE deleting rows — the .joblib files are named by them.
    model_ids = (
        await db.execute(
            select(MLModel.id).where(
                MLModel.tenant_id == tenant.id, MLModel.dataset_id == did
            )
        )
    ).scalars().all()

    # Children before parents (scores → models → dataset), all tenant-scoped.
    if model_ids:
        await db.execute(
            delete(Score).where(
                Score.tenant_id == tenant.id, Score.model_id.in_(model_ids)
            )
        )
    await db.execute(
        delete(MLModel).where(MLModel.tenant_id == tenant.id, MLModel.dataset_id == did)
    )
    await db.execute(
        delete(Dataset).where(Dataset.tenant_id == tenant.id, Dataset.id == did)
    )
    await db.commit()

    # DB is clean; now the files (filesystem ops, after the commit).
    delete_dataset_csv(tenant.id, did)
    for mid in model_ids:
        delete_model_artifact(tenant.id, mid)

    return RedirectResponse(url="/datasets?apagado=1", status_code=303)


@router.post("/apagar-tudo")
async def delete_all_data(
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    """Erase all of this tenant's lead data — database rows AND files on disk.

    Honors the right to erasure (LGPD art. 18): a customer can wipe everything we
    hold about their leads. Deletes (tenant-scoped) scores → models → datasets,
    then removes the tenant's CSVs and model artifacts from disk. The account
    itself (the tenants row / Supabase login) is kept, so they can start over.
    """
    # Delete children before parents to respect foreign keys (scores ref models,
    # models ref datasets). All scoped by tenant_id — isolation is sacred.
    await db.execute(delete(Score).where(Score.tenant_id == tenant.id))
    await db.execute(delete(MLModel).where(MLModel.tenant_id == tenant.id))
    await db.execute(delete(Dataset).where(Dataset.tenant_id == tenant.id))
    await db.commit()

    # DB is clean; now remove the personal data sitting on disk (runs after the
    # commit — it's a filesystem op, not part of the transaction).
    delete_tenant_files(tenant.id)

    return RedirectResponse(url="/dashboard?apagado=1", status_code=303)
