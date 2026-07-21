"""Where uploaded CSVs and trained model artifacts live on disk.

Hybrid storage strategy (passo 4): files go to the local filesystem, keyed by
tenant + id — NOT into Postgres. On Supabase free the database has only 500MB
and holds metadata; the CSV/.joblib go to disk (or, later, Supabase Storage).

Durability: local disk is a fast cache; the durable copy lives in Supabase
Storage (see engine.object_store). Saves mirror to Storage; reads download from
Storage when the local cache was wiped (ephemeral disk); deletes remove from
both. When Storage isn't configured (tests, local dev) the object_store calls are
no-ops and everything runs off local disk exactly as before.

Two consequences callers must respect:
  - A truly missing file (not in cache nor Storage) means "ask the user to
    re-upload", never a crash.
  - Paths are deterministic from (tenant_id, id), so the trainer can find a
    dataset's CSV from its id alone. Everything is namespaced by tenant_id
    first — defense in depth for tenant isolation and easy per-tenant cleanup.
"""
import shutil
from pathlib import Path
from uuid import UUID

import pandas as pd

from engine import object_store

# Project root = the parent of the engine/ package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
UPLOADS_DIR = ARTIFACTS_ROOT / "uploads"


def dataset_csv_path(tenant_id: UUID, dataset_id: UUID) -> Path:
    """Absolute path where this dataset's CSV is (or will be) stored."""
    return UPLOADS_DIR / str(tenant_id) / f"{dataset_id}.csv"


def new_leads_csv_path(tenant_id: UUID, batch_id: UUID) -> Path:
    """Absolute path for an uploaded batch of NEW leads to be scored.

    Kept under the tenant's uploads folder (in a `novos/` subfolder) so the same
    erasure (delete_tenant_files) wipes it too. These are scored on demand and
    not training data, but they're still personal data — same rules apply.
    """
    return UPLOADS_DIR / str(tenant_id) / "novos" / f"{batch_id}.csv"


def save_new_leads_csv(tenant_id: UUID, batch_id: UUID, content: bytes) -> Path:
    """Persist an uploaded batch of new leads, creating the folder if needed."""
    path = new_leads_csv_path(tenant_id, batch_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    object_store.upload(to_relpath(path), content)
    return path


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
    object_store.upload(to_relpath(path), content)
    return path


def delete_dataset_csv(tenant_id: UUID, dataset_id: UUID) -> None:
    """Remove a dataset's saved CSV from disk and durable storage. No-op if gone."""
    path = dataset_csv_path(tenant_id, dataset_id)
    path.unlink(missing_ok=True)
    object_store.remove(to_relpath(path))


def delete_model_artifact(tenant_id: UUID, model_id: UUID) -> None:
    """Remove a model's .joblib artifact from disk and durable storage. No-op if gone."""
    path = model_artifact_path(tenant_id, model_id)
    path.unlink(missing_ok=True)
    object_store.remove(to_relpath(path))


def delete_tenant_files(tenant_id: UUID) -> None:
    """Erase ALL of a tenant's files on disk — uploaded CSVs and model artifacts.

    Used to honor the right to erasure (LGPD art. 18): when a customer deletes
    their data we must remove the personal data we hold on disk, not only the
    database rows. Files live in two tenant-namespaced folders; we wipe both.
    Ignores missing folders so it's safe to call even if nothing was ever saved.
    Wipes both the local cache and the durable copy in Supabase Storage.
    """
    for folder in (UPLOADS_DIR / str(tenant_id), ARTIFACTS_ROOT / str(tenant_id)):
        shutil.rmtree(folder, ignore_errors=True)
        object_store.remove_prefix(to_relpath(folder))


def ensure_local_file(path: Path) -> bool:
    """Make sure `path` exists locally, pulling it from durable storage if the
    local cache was wiped (ephemeral disk). Returns True if the file is available.

    Used before reading an artifact/CSV so a fresh container transparently
    repopulates its cache from Supabase Storage instead of failing.
    """
    if path.exists():
        return True
    content = object_store.download(to_relpath(path))
    if content is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return True


def dataset_csv_available(tenant_id: UUID, dataset_id: UUID) -> bool:
    """True if the dataset's CSV can still be read — locally or from durable storage.

    Survives an ephemeral-disk wipe: the file may be gone from local disk but
    still live in Supabase Storage, in which case it's recoverable.
    """
    path = dataset_csv_path(tenant_id, dataset_id)
    return path.exists() or object_store.exists(to_relpath(path))


def load_dataset_csv(path: Path) -> pd.DataFrame:
    """Read a previously-saved CSV back into a DataFrame.

    Tries utf-8 then latin-1, mirroring how it was read at upload time
    (Brazilian Excel exports are often latin-1). The file was already validated
    on upload, so this stays simple. If the local cache was wiped, it's fetched
    from durable storage first. Raises FileNotFoundError only if the file is gone
    everywhere — the caller turns that into a friendly re-upload message.
    """
    ensure_local_file(path)
    if not path.exists():
        raise FileNotFoundError(path)
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Não foi possível ler o CSV salvo em {path}")
