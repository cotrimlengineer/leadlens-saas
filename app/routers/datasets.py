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
from fastapi import APIRouter, BackgroundTasks, Depends, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.models import Dataset, Tenant
from engine.storage import dataset_csv_path, save_dataset_csv, to_relpath
from engine.trainer import run_training

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/datasets", tags=["datasets"])

# Valid roles a column can be assigned in the mapping screen.
VALID_ROLES = {"numeric", "categorical", "ignore"}

# Limits — never trust user input (CLAUDE.md, regra 4).
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PREVIEW_ROWS = None  # we read the whole file to count rows; sampling comes later


def _render_upload_error(request: Request, message: str, status_code: int = 400):
    """Re-render the upload form with a friendly error message.

    Returned into the same HTMX target as the form, so the user stays on the
    upload screen and just sees what went wrong.
    """
    return templates.TemplateResponse(
        "partials/_upload_form.html",
        {"request": request, "error": message},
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

    Returns a list of dicts the mapping template can iterate over:
        [{"name": "idade", "type": "numeric"}, {"name": "cidade", "type": "categorical"}]
    """
    columns = []
    for name in df.columns:
        if pd.api.types.is_numeric_dtype(df[name]):
            col_type = "numeric"
        else:
            col_type = "categorical"
        columns.append({"name": str(name), "type": col_type})
    return columns


@router.get("/upload")
async def upload_page(request: Request, tenant: Tenant = Depends(get_current_tenant)):
    """Show the upload screen (drop zone)."""
    return templates.TemplateResponse("upload.html", {"request": request})


@router.post("/upload")
async def upload_csv(
    request: Request,
    file: UploadFile | None = None,
    tenant: Tenant = Depends(get_current_tenant),
):
    """Receive a CSV, validate it, detect columns, and return the mapping screen.

    Validations:
      - a file was actually sent
      - extension is .csv
      - size is under 10 MB
      - it parses as a CSV in utf-8 or latin-1

    On success returns the mapping partial (mapping.html) via HTMX.
    On any failure returns the upload form again with a friendly message.
    """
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

    # Persist the raw CSV now, keyed by a freshly-minted dataset_id. The actual
    # Dataset row is only created later (in /mapping), but we mint the id here so
    # the file is named by it and the two stay linked. If the user abandons the
    # mapping screen, we're left with an orphan file (cheap; cleaned up later).
    dataset_id = uuid.uuid4()
    save_dataset_csv(tenant.id, dataset_id, content)

    return templates.TemplateResponse(
        "mapping.html",
        {
            "request": request,
            "dataset_id": str(dataset_id),
            "filename": filename,
            "row_count": row_count,
            "columns": columns,
        },
    )


def _parse_mapping_form(form) -> tuple[dict, list[str]]:
    """Pull the per-column roles out of the mapping form.

    For each column i, the form sends a hidden `colname__i` and a select `role__i`.
    Returns (column_mapping, ordered_column_names).
    """
    mapping: dict[str, str] = {}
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
        mapping[col_name] = role
        columns.append(col_name)
    return mapping, columns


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
    row_count_raw = form.get("row_count")
    dataset_id_raw = (form.get("dataset_id") or "").strip()

    mapping, columns = _parse_mapping_form(form)

    def _error(message: str):
        # Re-render the mapping screen preserving the user's choices.
        cols = [{"name": c, "type": mapping.get(c, "categorical")} for c in columns]
        return templates.TemplateResponse(
            "mapping.html",
            {
                "request": request,
                "dataset_id": dataset_id_raw,
                "filename": filename,
                "row_count": row_count_raw or 0,
                "columns": cols,
                "target_column": target_column,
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

    # --- Persist. tenant_id comes from the logged-in tenant (isolation is sacred). ---
    # The Dataset id is the same one used to name the CSV saved in /upload, so the
    # trainer can later find the file from this row's id alone.
    dataset = Dataset(
        id=dataset_id,
        tenant_id=tenant.id,
        filename=filename,
        column_mapping=mapping,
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
