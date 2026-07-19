"""Tests for the 1-click demo onboarding (POST /datasets/demo).

Drives the real endpoint with a TestClient and a fake tenant/session; the
background trainer is replaced by a no-op (training itself is covered by
test_trainer). What matters here: the Dataset row is created for the right
tenant with the predefined mapping, the sample CSV lands in the tenant's
folder on disk, and the user is redirected to the dashboard polling THIS
dataset's training.
"""
import uuid
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

import app.routers.datasets as datasets
from app.dependencies import get_current_tenant, get_db
from app.main import app
from engine.storage import dataset_csv_path, delete_tenant_files


class _FakeTenant:
    def __init__(self):
        self.id = uuid.uuid4()


class _FakeResult:
    def scalar_one(self):
        return 0  # tenant sem datasets — abaixo do limite do plano


class _FakeSession:
    """Only what the demo route touches: execute() (count) + add() + commit()."""

    def __init__(self):
        self.added = []

    async def execute(self, stmt):
        return _FakeResult()

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        pass


@pytest.fixture
def client():
    tenant = _FakeTenant()
    session = _FakeSession()
    trained_ids = []

    async def _fake_db():
        yield session

    async def _fake_run_training(dataset_id):
        trained_ids.append(dataset_id)

    app.dependency_overrides[get_current_tenant] = lambda: tenant
    app.dependency_overrides[get_db] = _fake_db
    original = datasets.run_training
    datasets.run_training = _fake_run_training
    with TestClient(app) as c:
        c.tenant = tenant
        c.session = session
        c.trained_ids = trained_ids
        yield c
    datasets.run_training = original
    app.dependency_overrides.pop(get_current_tenant, None)
    app.dependency_overrides.pop(get_db, None)
    delete_tenant_files(tenant.id)


def test_demo_creates_dataset_and_kicks_training(client):
    r = client.post("/datasets/demo", follow_redirects=False)
    assert r.status_code == 303

    # Redirects to the dashboard polling THIS dataset's training.
    location = urlparse(r.headers["location"])
    assert location.path == "/dashboard"
    dataset_id = uuid.UUID(parse_qs(location.query)["treinando"][0])

    # The Dataset row: right tenant, predefined mapping, ready to train.
    assert len(client.session.added) == 1
    dataset = client.session.added[0]
    assert dataset.id == dataset_id
    assert dataset.tenant_id == client.tenant.id
    assert dataset.column_mapping == datasets.DEMO_MAPPING
    assert dataset.target_column == datasets.DEMO_TARGET
    assert dataset.identifier_column == datasets.DEMO_IDENTIFIER
    assert dataset.row_count and dataset.row_count >= 10

    # The sample CSV was copied into the tenant's own uploads folder…
    assert dataset_csv_path(client.tenant.id, dataset_id).exists()
    # …and the background training was fired for this dataset.
    assert client.trained_ids == [dataset_id]


def test_demo_labels_cover_every_column(client):
    # Every mapped column has a friendly pt-BR label (the demo skips the
    # mapping screen, so nothing may fall back to raw column names).
    assert set(datasets.DEMO_LABELS) == set(datasets.DEMO_MAPPING)
