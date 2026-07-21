"""Durable object storage backing the local filesystem cache.

The Render free tier has an ephemeral disk: every deploy/restart wipes uploaded
CSVs and trained .joblib artifacts. To survive that, files are written to local
disk (fast) AND mirrored to Supabase Storage (durable). On a fresh container the
local cache is empty, so reads fall back to downloading from Storage.

Opt-in: when SUPABASE_STORAGE_BUCKET is not set (tests, local dev) every function
is a no-op and the app runs purely off local disk — exactly as before. Set the
bucket in production and durability turns on with zero code changes elsewhere.

Keys are the project-relative POSIX path (engine.storage.to_relpath), which is
already namespaced by tenant_id first — so tenant isolation and per-tenant
erasure carry over to Storage unchanged.

We read env vars directly (not app.config) on purpose: engine/ must stay
importable by the pure-ML tests without booting the app settings/DB.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


class _NullBackend:
    """No durable storage configured — every operation is a harmless no-op."""

    enabled = False

    def upload(self, key: str, content: bytes) -> None:
        pass

    def download(self, key: str) -> bytes | None:
        return None

    def remove(self, key: str) -> None:
        pass

    def remove_prefix(self, prefix: str) -> None:
        pass

    def exists(self, key: str) -> bool:
        return False


class _SupabaseBackend:
    """Mirrors files to a private Supabase Storage bucket via the service key.

    All network calls are best-effort and defensive: a Storage hiccup must never
    crash a request. A failed upload is logged (durability lost for that file);
    a failed download returns None (caller shows a friendly "reenvie" message).
    """

    enabled = True

    def __init__(self, url: str, key: str, bucket: str):
        from supabase import create_client

        self._client = create_client(url, key)
        self._bucket = bucket
        self._ensured = False

    def _store(self):
        store = self._client.storage
        if not self._ensured:
            try:
                store.create_bucket(self._bucket, options={"public": False})
            except Exception:
                pass  # already exists (or a race) — either way, it's there now
            self._ensured = True
        return store.from_(self._bucket)

    def upload(self, key: str, content: bytes) -> None:
        opts = {"content-type": "application/octet-stream", "upsert": "true"}
        try:
            self._store().upload(path=key, file=content, file_options=opts)
        except Exception:
            try:
                # Already exists / upsert unsupported by this client version.
                self._store().update(path=key, file=content, file_options=opts)
            except Exception:
                logger.warning("Storage upload falhou para %s (durabilidade perdida).", key)

    def download(self, key: str) -> bytes | None:
        try:
            return self._store().download(key)
        except Exception:
            return None

    def remove(self, key: str) -> None:
        try:
            self._store().remove([key])
        except Exception:
            logger.warning("Storage remove falhou para %s.", key)

    def exists(self, key: str) -> bool:
        folder, _, name = key.rpartition("/")
        try:
            items = self._store().list(folder)
        except Exception:
            return False
        return any(item.get("name") == name for item in items)

    def remove_prefix(self, prefix: str) -> None:
        store = self._store()
        prefix = prefix.rstrip("/")

        def walk(folder: str) -> None:
            try:
                items = store.list(folder)
            except Exception:
                return
            files: list[str] = []
            for item in items:
                name = item.get("name")
                if not name:
                    continue
                full = f"{folder}/{name}" if folder else name
                if item.get("id") is None:  # supabase marks subfolders with id=None
                    walk(full)
                else:
                    files.append(full)
            if files:
                try:
                    store.remove(files)
                except Exception:
                    logger.warning("Storage remove_prefix falhou em %s.", folder)

        walk(prefix)


# Built once on first use; tests may override by assigning a fake to `_backend`.
_backend: _NullBackend | _SupabaseBackend | None = None


def _build_backend():
    bucket = os.environ.get("SUPABASE_STORAGE_BUCKET", "").strip()
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
    if bucket and url and key:
        try:
            return _SupabaseBackend(url, key, bucket)
        except Exception:
            logger.exception("Não foi possível iniciar o Supabase Storage; usando só disco local.")
    return _NullBackend()


def _get_backend():
    global _backend
    if _backend is None:
        _backend = _build_backend()
    return _backend


def enabled() -> bool:
    return _get_backend().enabled


def upload(key: str, content: bytes) -> None:
    _get_backend().upload(key, content)


def download(key: str) -> bytes | None:
    return _get_backend().download(key)


def remove(key: str) -> None:
    _get_backend().remove(key)


def remove_prefix(prefix: str) -> None:
    _get_backend().remove_prefix(prefix)


def exists(key: str) -> bool:
    return _get_backend().exists(key)
