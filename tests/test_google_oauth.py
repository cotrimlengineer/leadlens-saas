"""Tests for the Google OAuth (PKCE) flow — /auth/google and /auth/callback.

No network: the code→session exchange (`_exchange_code`) is monkeypatched.
What we verify is OUR side of the contract: the authorize redirect carries a
real PKCE challenge, the verifier travels in an HttpOnly cookie, and the
callback handles success and every failure mode with friendly pt-BR messages.
"""
import base64
import hashlib
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

import app.routers.auth as auth
from app.config import get_settings
from app.main import app

settings = get_settings()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# --- /auth/google: starts the PKCE dance ----------------------------------------

def test_google_login_redirects_to_supabase_authorize(client):
    r = client.get("/auth/google", follow_redirects=False)
    assert r.status_code == 303

    url = urlparse(r.headers["location"])
    assert r.headers["location"].startswith(settings.supabase_url)
    assert url.path.endswith("/auth/v1/authorize")

    params = parse_qs(url.query)
    assert params["provider"] == ["google"]
    assert params["code_challenge_method"] == ["s256"]
    assert params["redirect_to"][0].endswith("/auth/callback")

    # The challenge must be the S256 hash of the verifier we set in the cookie.
    verifier = r.cookies[auth.OAUTH_VERIFIER_COOKIE]
    expected = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    assert params["code_challenge"] == [expected]

    set_cookie = ", ".join(v for k, v in r.headers.multi_items() if k.lower() == "set-cookie")
    assert "HttpOnly" in set_cookie  # o verifier nunca fica legível por JS


# --- /auth/callback: happy path ---------------------------------------------------

def test_callback_exchanges_code_and_logs_in(client, monkeypatch):
    exchanged = {}

    def _fake_exchange(code, verifier):
        exchanged["code"] = code
        exchanged["verifier"] = verifier
        return {"access_token": "jwt-de-teste", "expires_in": 3600}

    monkeypatch.setattr(auth, "_exchange_code", _fake_exchange)

    client.cookies.set(auth.OAUTH_VERIFIER_COOKIE, "verifier-abc", path="/auth")
    r = client.get("/auth/callback?code=codigo-do-google", follow_redirects=False)

    assert r.status_code == 303
    assert r.headers["location"] == "/dashboard"
    assert exchanged == {"code": "codigo-do-google", "verifier": "verifier-abc"}

    set_cookie = ", ".join(v for k, v in r.headers.multi_items() if k.lower() == "set-cookie")
    assert "sb_access_token=jwt-de-teste" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "oauth_code_verifier" in set_cookie  # o verifier é limpo após o uso


# --- /auth/callback: failure modes, all friendly ---------------------------------

def test_callback_provider_error_is_friendly(client):
    r = client.get("/auth/callback?error=access_denied&error_description=user+denied")
    assert r.status_code == 400
    assert "cancelado" in r.text
    assert "Traceback" not in r.text


def test_callback_without_code_is_friendly(client):
    r = client.get("/auth/callback")
    assert r.status_code == 400
    assert "Tente entrar novamente" in r.text


def test_callback_without_verifier_cookie_is_friendly(client):
    r = client.get("/auth/callback?code=abc")
    assert r.status_code == 400
    assert "Tente de novo" in r.text


def test_callback_exchange_failure_is_friendly(client, monkeypatch):
    def _boom(code, verifier):
        raise RuntimeError("supabase fora do ar")

    monkeypatch.setattr(auth, "_exchange_code", _boom)
    client.cookies.set(auth.OAUTH_VERIFIER_COOKIE, "verifier-abc", path="/auth")
    r = client.get("/auth/callback?code=abc")
    assert r.status_code == 502
    assert "Não foi possível concluir o login" in r.text
    assert "Traceback" not in r.text


def test_callback_session_without_token_is_friendly(client, monkeypatch):
    monkeypatch.setattr(auth, "_exchange_code", lambda code, verifier: {"user": {}})
    client.cookies.set(auth.OAUTH_VERIFIER_COOKIE, "verifier-abc", path="/auth")
    r = client.get("/auth/callback?code=abc")
    assert r.status_code == 502
    assert "Não foi possível concluir o login" in r.text
