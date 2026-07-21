"""Tests for the 'pontuar leads novos' flow (POST/GET /scoring/novos).

The customer uploads a CSV WITHOUT the conversion column; we validate the
feature columns match the model, score each lead, and offer a CSV download.

Like test_upload, we drive the real endpoints with a TestClient and fake the
auth tenant. The endpoints also need the tenant's active model, so instead of a
real database we patch `_load_active_pipeline` to return a pipeline we train
in-process from the bundled sample CSV (engine.trainer.train_pipeline is pure).
"""
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.routers.scoring as scoring
from app.dependencies import get_current_tenant, get_db
from app.main import app
from engine.storage import delete_tenant_files, save_new_leads_csv
from engine.trainer import train_pipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "app" / "static"

# Column roles for the bundled sample (nome/email carry no signal → ignore).
COLUMN_MAPPING = {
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
TARGET = "fechou"


class _FakeTenant:
    def __init__(self):
        self.id = uuid.uuid4()


class _FakeDataset:
    column_mapping = COLUMN_MAPPING
    target_column = TARGET
    column_labels = {"pediu_demo": "Pediu demonstração"}
    identifier_column = "nome"


@pytest.fixture(scope="module")
def trained_pipeline():
    df = pd.read_csv(SAMPLE_DIR / "exemplo_leads.csv")
    pipeline, _ = train_pipeline(df, COLUMN_MAPPING, TARGET)
    return pipeline


@pytest.fixture
def client(trained_pipeline):
    tenant = _FakeTenant()

    async def _fake_db():
        yield None  # patched _load_active_pipeline never touches the session

    async def _fake_load(db, t):
        return object(), _FakeDataset(), trained_pipeline

    async def _fake_active_model(db, tenant_id):
        return object()  # truthy: the page shows the upload form, not the empty state

    app.dependency_overrides[get_current_tenant] = lambda: tenant
    app.dependency_overrides[get_db] = _fake_db
    originals = (scoring._load_active_pipeline, scoring._active_model)
    scoring._load_active_pipeline = _fake_load
    scoring._active_model = _fake_active_model
    with TestClient(app) as c:
        c.tenant = tenant
        yield c
    scoring._load_active_pipeline, scoring._active_model = originals
    app.dependency_overrides.pop(get_current_tenant, None)
    app.dependency_overrides.pop(get_db, None)
    delete_tenant_files(tenant.id)


def _new_leads_bytes(drop_a_feature=False):
    """The sample new-leads CSV bytes, optionally missing a feature column."""
    df = pd.read_csv(SAMPLE_DIR / "exemplo_leads_novos.csv")
    if drop_a_feature:
        df = df.drop(columns=["pediu_demo"])
    return df.to_csv(index=False).encode("utf-8")


def _post(client, content, filename="novos.csv", consent="1"):
    files = {"file": (filename, content, "text/csv")}
    data = {"consent": consent} if consent is not None else {}
    return client.post("/scoring/novos", files=files, data=data)


# --- Happy path --------------------------------------------------------------
def test_scores_new_leads_and_offers_download(client):
    r = _post(client, _new_leads_bytes())
    assert r.status_code == 200
    assert "leads pontuados" in r.text
    assert "Baixar CSV" in r.text
    assert "Baixar Excel" in r.text
    assert "/scoring/novos/export?batch_id=" in r.text
    assert "formato=xlsx" in r.text
    assert "Traceback" not in r.text


# --- Column mismatch ---------------------------------------------------------
def test_missing_feature_column_is_friendly(client):
    r = _post(client, _new_leads_bytes(drop_a_feature=True))
    assert r.status_code == 400
    assert "Faltou" in r.text
    assert "pediu_demo" in r.text
    assert "Traceback" not in r.text


# --- Validations -------------------------------------------------------------
def test_requires_consent(client):
    r = _post(client, _new_leads_bytes(), consent=None)
    assert r.status_code == 400
    assert "declaração" in r.text.lower()


def test_rejects_non_csv(client):
    r = _post(client, b"qualquer coisa", filename="notas.txt")
    assert r.status_code == 400
    assert "precisa ser um CSV" in r.text


def test_rejects_empty_file(client):
    r = _post(client, b"")
    assert r.status_code == 400
    assert "vazio" in r.text


# --- Page renders ------------------------------------------------------------
def test_page_renders_with_model(client):
    r = client.get("/scoring/novos")
    assert r.status_code == 200
    assert "Pontuar leads novos" in r.text


# --- Export re-scores the saved batch ---------------------------------------
def test_export_returns_csv_for_saved_batch(client):
    batch_id = uuid.uuid4()
    save_new_leads_csv(client.tenant.id, batch_id, _new_leads_bytes())
    r = client.get(f"/scoring/novos/export?batch_id={batch_id}")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    text = r.content.decode("utf-8-sig")
    assert "score_%" in text
    assert "classificacao" in text
    assert "principais_fatores" in text


def test_export_returns_xlsx_when_requested(client):
    batch_id = uuid.uuid4()
    save_new_leads_csv(client.tenant.id, batch_id, _new_leads_bytes())
    r = client.get(f"/scoring/novos/export?batch_id={batch_id}&formato=xlsx")
    assert r.status_code == 200
    assert "spreadsheetml" in r.headers["content-type"]
    assert r.content[:2] == b"PK"  # assinatura de arquivo .xlsx (zip)
    assert ".xlsx" in r.headers["content-disposition"]


def test_export_unknown_batch_redirects(client):
    r = client.get(
        f"/scoring/novos/export?batch_id={uuid.uuid4()}", follow_redirects=False
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/scoring/novos"
