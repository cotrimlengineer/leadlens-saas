"""Tests for the on-disk storage helpers — focused on erasure (LGPD art. 18).

These write under the real artifacts/ tree but use random tenant UUIDs and clean
up after themselves, so they never touch a real tenant's data.
"""
import uuid

import pytest

from engine import object_store
from engine.storage import (
    dataset_csv_available,
    dataset_csv_path,
    delete_dataset_csv,
    delete_tenant_files,
    ensure_local_file,
    load_dataset_csv,
    model_artifact_path,
    save_dataset_csv,
    to_relpath,
)


def test_save_and_delete_dataset_csv():
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    try:
        save_dataset_csv(tenant_id, dataset_id, b"a,b\n1,2\n")
        assert dataset_csv_path(tenant_id, dataset_id).exists()

        delete_dataset_csv(tenant_id, dataset_id)
        assert not dataset_csv_path(tenant_id, dataset_id).exists()

        # idempotent: deleting again is a no-op, not an error
        delete_dataset_csv(tenant_id, dataset_id)
    finally:
        delete_tenant_files(tenant_id)


def test_delete_tenant_files_wipes_csv_and_artifacts():
    tenant_id, dataset_id, model_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    save_dataset_csv(tenant_id, dataset_id, b"x\n1\n")
    artifact = model_artifact_path(tenant_id, model_id)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"fake-model")

    assert dataset_csv_path(tenant_id, dataset_id).exists()
    assert artifact.exists()

    delete_tenant_files(tenant_id)

    assert not dataset_csv_path(tenant_id, dataset_id).exists()
    assert not artifact.exists()
    # safe to call when there's nothing left
    delete_tenant_files(tenant_id)


# --- Durable storage (Supabase Storage) behavior, with an in-memory fake -------
class _FakeBackend:
    """In-memory stand-in for Supabase Storage, keyed like the real one."""

    enabled = True

    def __init__(self):
        self.store: dict[str, bytes] = {}

    def upload(self, key, content):
        self.store[key] = bytes(content)

    def download(self, key):
        return self.store.get(key)

    def remove(self, key):
        self.store.pop(key, None)

    def remove_prefix(self, prefix):
        prefix = prefix.rstrip("/") + "/"
        for key in [k for k in self.store if k.startswith(prefix)]:
            del self.store[key]

    def exists(self, key):
        return key in self.store


@pytest.fixture
def fake_storage():
    """Enable a fake durable backend for the duration of a test."""
    previous = object_store._backend
    backend = _FakeBackend()
    object_store._backend = backend
    try:
        yield backend
    finally:
        object_store._backend = previous


def test_save_mirrors_to_durable_storage(fake_storage):
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    try:
        path = save_dataset_csv(tenant_id, dataset_id, b"a,b\n1,2\n")
        assert fake_storage.download(to_relpath(path)) == b"a,b\n1,2\n"
    finally:
        delete_tenant_files(tenant_id)


def test_load_recovers_from_storage_after_local_wipe(fake_storage):
    """The core promise: local file gone (ephemeral disk) but Storage has it."""
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    try:
        path = save_dataset_csv(tenant_id, dataset_id, b"col\n1\n2\n")
        path.unlink()  # simulate the redeploy wiping the local cache
        assert not path.exists()

        df = load_dataset_csv(path)  # should transparently re-download
        assert list(df["col"]) == [1, 2]
        assert path.exists()  # cache repopulated
    finally:
        delete_tenant_files(tenant_id)


def test_ensure_local_file_pulls_artifact_from_storage(fake_storage):
    tenant_id, model_id = uuid.uuid4(), uuid.uuid4()
    artifact = model_artifact_path(tenant_id, model_id)
    try:
        object_store.upload(to_relpath(artifact), b"fake-model")
        assert not artifact.exists()

        assert ensure_local_file(artifact) is True
        assert artifact.read_bytes() == b"fake-model"
    finally:
        delete_tenant_files(tenant_id)


def test_dataset_csv_available_when_only_in_storage(fake_storage):
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    try:
        path = save_dataset_csv(tenant_id, dataset_id, b"x\n1\n")
        path.unlink()
        assert not path.exists()
        assert dataset_csv_available(tenant_id, dataset_id) is True
    finally:
        delete_tenant_files(tenant_id)


def test_erasure_wipes_durable_storage_too(fake_storage):
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    path = save_dataset_csv(tenant_id, dataset_id, b"x\n1\n")
    key = to_relpath(path)
    assert fake_storage.exists(key)

    delete_tenant_files(tenant_id)

    assert not fake_storage.exists(key)
    assert dataset_csv_available(tenant_id, dataset_id) is False


def test_delete_dataset_csv_removes_from_storage(fake_storage):
    tenant_id, dataset_id = uuid.uuid4(), uuid.uuid4()
    try:
        path = save_dataset_csv(tenant_id, dataset_id, b"x\n1\n")
        key = to_relpath(path)
        assert fake_storage.exists(key)

        delete_dataset_csv(tenant_id, dataset_id)
        assert not fake_storage.exists(key)
    finally:
        delete_tenant_files(tenant_id)
