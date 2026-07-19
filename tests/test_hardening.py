"""Tests for the pre-launch hardening: CSRF (same-origin), rate limiting,
plan limits and the password minimum.

All drive real endpoints with a TestClient. TestClient sends no browser
headers (Origin/Sec-Fetch-Site), so it exercises the "non-browser client
passes" path by default; the CSRF tests add the headers explicitly.
"""
import io
import uuid

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_current_tenant, get_db
from app.main import app
from app.plans import PLAN_LIMITS, limits_for
from engine.storage import delete_tenant_files


class _FakeTenant:
    def __init__(self, plan="free"):
        self.id = uuid.uuid4()
        self.plan = plan


@pytest.fixture
def anon_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client():
    tenant = _FakeTenant()

    async def _fake_db():
        yield None

    app.dependency_overrides[get_current_tenant] = lambda: tenant
    app.dependency_overrides[get_db] = _fake_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(get_current_tenant, None)
    app.dependency_overrides.pop(get_db, None)
    delete_tenant_files(tenant.id)  # a valid upload saves the CSV to disk


# --- CSRF: same-origin enforcement ---------------------------------------------

def test_cross_site_post_is_blocked_by_origin(anon_client):
    r = anon_client.post(
        "/auth/logout",
        headers={"Origin": "https://evil.example", "Host": "leadlens.app"},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert "bloqueada" in r.text


def test_cross_site_post_is_blocked_by_sec_fetch_site(anon_client):
    r = anon_client.post(
        "/auth/logout", headers={"Sec-Fetch-Site": "cross-site"}, follow_redirects=False
    )
    assert r.status_code == 403


def test_same_origin_post_passes(anon_client):
    r = anon_client.post(
        "/auth/logout",
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
        follow_redirects=False,
    )
    assert r.status_code == 303  # the normal logout redirect


def test_null_origin_post_is_blocked(anon_client):
    r = anon_client.post("/auth/logout", headers={"Origin": "null"}, follow_redirects=False)
    assert r.status_code == 403


def test_cross_site_get_is_not_blocked(anon_client):
    # Reading pages cross-site is normal (links); only writes are protected.
    r = anon_client.get("/", headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 200


def test_non_browser_post_passes(anon_client):
    # No Origin/Sec-Fetch-Site (curl, monitors): outside a browser the session
    # cookie isn't attached by a third party — not a CSRF vector.
    r = anon_client.post("/auth/logout", follow_redirects=False)
    assert r.status_code == 303


# --- Rate limiting ----------------------------------------------------------------

def test_login_rate_limit_kicks_in(anon_client):
    # Posts WITHOUT credentials return 400 before touching Supabase — perfect
    # for hammering. Limit is 5/min: five 400s, then a friendly 429.
    for _ in range(5):
        r = anon_client.post("/auth/login", data={})
        assert r.status_code == 400
    r = anon_client.post("/auth/login", data={})
    assert r.status_code == 429
    assert "Muitas tentativas" in r.text
    assert r.headers["Retry-After"]


def test_rate_limit_is_per_path(anon_client):
    # Exhausting /auth/login must not lock the user out of other routes.
    for _ in range(6):
        anon_client.post("/auth/login", data={})
    r = anon_client.get("/")
    assert r.status_code == 200


# --- Limites por plano ---------------------------------------------------------

def test_limits_fall_back_to_free():
    assert limits_for(None) == PLAN_LIMITS["free"]
    assert limits_for("plano-inventado") == PLAN_LIMITS["free"]
    assert limits_for("pro") == PLAN_LIMITS["pro"]


def _csv_with_rows(n: int) -> bytes:
    lines = ["nome,idade,converteu"]
    lines += [f"Lead {i},{20 + i % 40},{i % 2}" for i in range(n)]
    return "\n".join(lines).encode("utf-8")


def test_upload_over_plan_row_limit_is_friendly(client):
    too_many = PLAN_LIMITS["free"]["max_rows"] + 1
    files = {"file": ("muitos.csv", io.BytesIO(_csv_with_rows(too_many)), "text/csv")}
    r = client.post("/datasets/upload", files=files, data={"consent": "1"})
    assert r.status_code == 400
    assert "Seu plano permite até" in r.text
    assert "Traceback" not in r.text


def test_upload_within_plan_limit_reaches_mapping(client):
    files = {"file": ("ok.csv", io.BytesIO(_csv_with_rows(50)), "text/csv")}
    r = client.post("/datasets/upload", files=files, data={"consent": "1"})
    assert r.status_code == 200
    assert "Seu plano permite até" not in r.text


# --- Senha mínima no cadastro ---------------------------------------------------

def test_short_password_is_rejected(anon_client):
    r = anon_client.post(
        "/auth/signup",
        data={"email": "x@y.com", "password": "curta12", "password_confirm": "curta12"},
    )
    assert r.status_code == 400
    assert "8 caracteres" in r.text


def test_cadastro_short_password_is_rejected(anon_client):
    r = anon_client.post(
        "/cadastro",
        data={"email": "x@y.com", "password": "curta12", "password_confirm": "curta12"},
    )
    assert r.status_code == 400
    assert "8 caracteres" in r.text
