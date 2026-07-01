"""Upload error-handling tests.

Every bad file the user can throw at /datasets/upload must come back as a
friendly pt-BR message inside the upload form — never a traceback or a 500.
We drive the real endpoint with a TestClient, faking an authenticated tenant
(upload itself doesn't touch the database, only the auth dependency).
"""
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_current_tenant
from app.main import app
from engine.storage import delete_tenant_files
from engine.trainer import has_two_outcomes


class _FakeTenant:
    """Just enough of a Tenant for the upload handler (it only reads .id)."""

    def __init__(self):
        self.id = uuid.uuid4()


@pytest.fixture
def client():
    tenant = _FakeTenant()
    app.dependency_overrides[get_current_tenant] = lambda: tenant
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_current_tenant, None)
    # Clean up any CSVs a successful upload saved to disk under this fake tenant.
    delete_tenant_files(tenant.id)


def _post(client, filename, content, consent="1"):
    files = {"file": (filename, content, "text/csv")}
    data = {"consent": consent} if consent is not None else {}
    return client.post("/datasets/upload", files=files, data=data)


def _csv_bytes(header, n_rows, encoding="utf-8"):
    """A valid CSV with a binary target ('fechou') and n_rows data rows."""
    lines = [header]
    for i in range(n_rows):
        lines.append(f"lead{i},{i % 2}")
    return ("\n".join(lines) + "\n").encode(encoding)


# (1) Not a CSV ---------------------------------------------------------------
def test_rejects_non_csv(client):
    r = _post(client, "notas.txt", b"qualquer coisa aqui")
    assert r.status_code == 400
    assert "precisa ser um CSV" in r.text
    assert "Traceback" not in r.text


# (2) No column usable as the conversion target -------------------------------
def test_no_usable_conversion_column_is_caught_by_guardrail():
    # At upload the file is fine; the problem shows up at mapping, where the
    # guardrail (save_mapping -> has_two_outcomes) rejects any target that
    # collapses to one class. Here EVERY column does, so nothing works.
    df = pd.DataFrame(
        {
            "ticket": [10.5, 20.1, 33.7, 8.0],   # continuous -> all nonzero -> 1 class
            "horas": [1, 2, 3, 4],               # count -> all nonzero -> 1 class
            "empresa": ["A Ltda", "B SA", "C ME", "D Eireli"],  # text -> all 0
        }
    )
    assert all(not has_two_outcomes(df[col]) for col in df.columns)


# (3) latin-1 with accents ----------------------------------------------------
def test_accepts_latin1_with_accents(client):
    # Accented HEADER so we can assert it was decoded correctly on the mapping
    # screen (which renders the column names).
    content = _csv_bytes("razão,fechou", 12, encoding="latin-1")
    r = _post(client, "leads.csv", content)
    assert r.status_code == 200
    assert "Mapeie suas colunas" in r.text  # we reached the mapping screen
    assert "razão" in r.text                # accent survived the latin-1 fallback
    assert "Traceback" not in r.text


# (4) Too few rows ------------------------------------------------------------
def test_rejects_too_few_rows(client):
    content = _csv_bytes("col,fechou", 8)
    r = _post(client, "poucos.csv", content)
    assert r.status_code == 400
    assert "pelo menos" in r.text
    assert "Traceback" not in r.text


# (5) Empty file and header-only ----------------------------------------------
def test_rejects_empty_file(client):
    r = _post(client, "vazio.csv", b"")
    assert r.status_code == 400
    assert "vazio" in r.text


def test_rejects_header_only(client):
    r = _post(client, "so_cabecalho.csv", b"nome,fechou\n")
    assert r.status_code == 400
    assert "não encontrei nenhum dado" in r.text.lower()


# (bonus) Consent is required before any data is read -------------------------
def test_requires_consent(client):
    content = _csv_bytes("col,fechou", 12)
    r = _post(client, "leads.csv", content, consent=None)
    assert r.status_code == 400
    assert "declaração" in r.text.lower()
