"""Security regression tests.

Covers the fixes from the security audit: CSV formula injection in exports,
fail-closed environment default, security headers, POST-only logout, and the
friendly handling of a garbage dataset_id in /scoring/status.
"""
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import get_current_tenant, get_db
from app.main import app
from app.routers.scoring import _excel_safe, _results_to_csv


class _FakeTenant:
    def __init__(self):
        self.id = uuid.uuid4()


@pytest.fixture
def anon_client():
    """Client with no auth override — for public endpoints."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client():
    """Client with a fake logged-in tenant and a no-op DB session."""
    tenant = _FakeTenant()

    async def _fake_db():
        yield None

    app.dependency_overrides[get_current_tenant] = lambda: tenant
    app.dependency_overrides[get_db] = _fake_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_current_tenant, None)
    app.dependency_overrides.pop(get_db, None)


# --- CSV formula injection (exports open in Excel) ---------------------------

def test_excel_safe_neutralizes_formula_prefixes():
    for dangerous in ("=cmd|'/c calc'!A1", "+SOMA(A1:A9)", "-2+3", "@import", "\tx", "\rx"):
        assert _excel_safe(dangerous) == "'" + dangerous
    # normal content passes through untouched
    assert _excel_safe("Maria Silva") == "Maria Silva"
    assert _excel_safe("maria@empresa.com.br") == "maria@empresa.com.br"
    assert _excel_safe(42) == 42
    assert _excel_safe(-3.5) == -3.5  # numbers aren't strings; never prefixed
    assert _excel_safe(None) is None


def test_export_csv_escapes_malicious_values_and_headers():
    results = [
        {
            "lead_data": {
                "nome": '=HYPERLINK("http://evil.com";"clique")',
                "=col_maligna": "ok",
            },
            "score": 0.9,
            "label": "hot",
            "top_drivers": [
                {"feature": "origem", "direction": "aumenta", "impact": 0.3, "value": "indicação"}
            ],
        }
    ]
    content = _results_to_csv(results, {})
    assert "'=HYPERLINK" in content       # value neutralized
    assert "'=col_maligna" in content     # header neutralized
    assert '"=HYPERLINK' not in content   # no raw formula cell survives


# --- Fail-closed environment default ------------------------------------------

def test_environment_defaults_to_production(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(
        _env_file=None,
        supabase_url="https://x.supabase.co",
        supabase_anon_key="k",
        supabase_service_key="k",
        database_url="postgresql+asyncpg://u:p@h/db",
        secret_key="s",
    )
    assert settings.environment == "production"
    assert settings.is_dev is False


# --- Security headers on every response ---------------------------------------

def test_security_headers_present(anon_client):
    r = anon_client.get("/")
    assert r.status_code == 200
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    csp = r.headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in csp
    assert "form-action 'self'" in csp


# --- Logout: POST-only, clears cookies -----------------------------------------

def test_logout_get_is_rejected(anon_client):
    r = anon_client.get("/auth/logout", follow_redirects=False)
    assert r.status_code == 405  # cross-site GET navigation can't force a logout


def test_logout_post_clears_cookies(anon_client):
    r = anon_client.post("/auth/logout", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/"
    set_cookie = ", ".join(v for k, v in r.headers.multi_items() if k.lower() == "set-cookie")
    assert "sb_access_token" in set_cookie
    assert "sb_refresh_token" in set_cookie


# --- /scoring/status with a hand-crafted (non-UUID) dataset_id ----------------

def test_training_status_with_garbage_dataset_id_is_friendly(client):
    r = client.get("/scoring/status?dataset_id=nao-e-um-uuid")
    assert r.status_code == 200
    assert "Traceback" not in r.text
    assert "falhou" in r.text.lower()
