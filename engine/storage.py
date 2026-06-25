"""Where uploaded CSVs and trained model artifacts live on disk.

Hybrid storage strategy (passo 4): files go to the local filesystem, keyed by
tenant + id — NOT into Postgres. On Supabase free the database has only 500MB
and holds metadata; the CSV/.joblib go to disk (or, later, Supabase Storage).

Two consequences callers must respect:
  - On free hosting the disk can be ephemeral (wiped on redeploy). A missing
    file means "ask the user to re-upload", never a crash.
  - Paths are deterministic from (tenant_id, id), so the trainer can find a
    dataset's CSV from its id alone. Everything is namespaced by tenant_id
    first — defense in depth for tenant isolation and easy per-tenant cleanup.
"""
from pathlib import Path
from uuid import UUID

import pandas as pd

# Project root = the parent of the engine/ package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
UPLOADS_DIR = ARTIFACTS_ROOT / "uploads"


def dataset_csv_path(tenant_id: UUID, dataset_id: UUID) -> Path:
    """Absolute path where this dataset's CSV is (or will be) stored."""
    return UPLOADS_DIR / str(tenant_id) / f"{dataset_id}.csv"


def model_artifact_path(tenant_id: UUID, model_id: UUID) -> Path:
    """Absolute path for a trained model's .joblib artifact.

    Matches the layout from the passo 4 spec: artifacts/{tenant_id}/{model_id}.joblib
    """
    return ARTIFACTS_ROOT / str(tenant_id) / f"{model_id}.joblib"


def to_relpath(path: Path) -> str:
    """Project-relative POSIX string — what we store in the database.

    Storing it relative (not absolute) keeps the value portable between the
    dev machine and the server, where the project lives under a different root.
    """
    return path.relative_to(PROJECT_ROOT).as_posix()


def save_dataset_csv(tenant_id: UUID, dataset_id: UUID, content: bytes) -> Path:
    """Persist the raw uploaded bytes, creating the tenant folder if needed.

    We store the original bytes (not a re-serialized DataFrame) so the file is
    byte-for-byte what the user sent — encoding and all.
    """
    path = dataset_csv_path(tenant_id, dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load_dataset_csv(path: Path) -> pd.DataFrame:
    """Read a previously-saved CSV back into a DataFrame.

    Tries utf-8 then latin-1, mirroring how it was read at upload time
    (Brazilian Excel exports are often latin-1). The file was already validated
    on upload, so this stays simple. Raises FileNotFoundError if the file is
    gone (ephemeral disk) — the caller turns that into a friendly re-upload msg.
    """
    if not path.exists():
        raise FileNotFoundError(path)
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Não foi possível ler o CSV salvo em {path}")
