"""Tests for the on-disk storage helpers — focused on erasure (LGPD art. 18).

These write under the real artifacts/ tree but use random tenant UUIDs and clean
up after themselves, so they never touch a real tenant's data.
"""
import uuid

from engine.storage import (
    dataset_csv_path,
    delete_dataset_csv,
    delete_tenant_files,
    model_artifact_path,
    save_dataset_csv,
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
