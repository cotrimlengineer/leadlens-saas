"""Authentication routes — login, signup, logout e Google OAuth via Supabase."""
import base64
import hashlib
import logging
import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Request, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
import json

from app.config import get_settings
from app.dependencies import ACCESS_TOKEN_COOKIE, REFRESH_TOKEN_COOKIE

APP_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=APP_DIR / "templates")

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()
logger = logging.getLogger(__name__)


def _set_access_cookie(response, access_token: str, expires_in: int | None) -> None:
    """Store the Supabase access token in an HttpOnly cookie.

    HttpOnly means JavaScript can't read it — protects the token from XSS.
    `secure=True` (only over HTTPS) in production; off in dev so localhost works.

    Only the access token is stored. There is no refresh flow yet, so keeping the
    long-lived refresh token in the browser would be pure exposure with no benefit
    — when the access token expires the user simply logs in again.
    """
    response.set_cookie(
        ACCESS_TOKEN_COOKIE,
        access_token,
        httponly=True,
        samesite="lax",
        secure=not settings.is_dev,
        max_age=expires_in or 3600,
        path="/",
    )


def _set_session_cookies(response, session) -> None:
    """Cookie da sessão a partir do objeto do supabase-py (login e-mail/senha)."""
    _set_access_cookie(response, session.access_token, getattr(session, "expires_in", None))


@router.post("/login")
async def login(request: Request):
    """Handle email/password login."""
    form_data = await request.form()
    email = form_data.get("email")
    password = form_data.get("password")

    if not email or not password:
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": "Email e senha são obrigatórios"},
            status_code=400,
        )

    try:
        from supabase import create_client
        supabase = create_client(settings.supabase_url, settings.supabase_anon_key)

        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password,
        })

        # Guarda a sessão no cookie e leva pro dashboard. A partir daqui, o
        # get_current_tenant consegue identificar o usuário em cada request.
        redirect = RedirectResponse(url="/dashboard", status_code=302)
        _set_session_cookies(redirect, response.session)
        return redirect

    except Exception:
        # Log the real reason server-side (without the e-mail — no PII in logs);
        # show the user a generic message so we don't leak internal detail.
        logger.warning("Falha no login.", exc_info=True)
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": "Não foi possível entrar. Verifique seu e-mail e senha e tente novamente."},
            status_code=401,
        )


@router.get("/signup")
async def signup_page(request: Request):
    """Show signup page."""
    return templates.TemplateResponse(request, "signup.html")


@router.post("/signup")
async def signup(request: Request):
    """Handle email/password signup."""
    form_data = await request.form()
    email = form_data.get("email")
    password = form_data.get("password")
    password_confirm = form_data.get("password_confirm")

    if not email or not password or not password_confirm:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Todos os campos são obrigatórios"},
            status_code=400,
        )

    if password != password_confirm:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "As senhas não correspondem"},
            status_code=400,
        )

    # Mesmo mínimo configurado no Supabase; validar aqui dá mensagem amigável
    # em pt-BR em vez do erro genérico do provedor.
    if len(password) < 8:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "A senha precisa ter pelo menos 8 caracteres."},
            status_code=400,
        )

    try:
        from supabase import create_client
        supabase = create_client(settings.supabase_url, settings.supabase_anon_key)

        response = supabase.auth.sign_up({
            "email": email,
            "password": password,
        })

        return RedirectResponse(url="/auth/login?signup_success=true", status_code=302)

    except Exception:
        logger.warning("Falha no cadastro.", exc_info=True)
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Não foi possível criar a conta. Verifique os dados e tente novamente."},
            status_code=400,
        )


# --- Google OAuth (PKCE) --------------------------------------------------------
#
# Fluxo server-side, sem JavaScript: /auth/google redireciona para o GoTrue do
# Supabase (que fala com o Google); o Google volta em /auth/callback com um
# `code`, que trocamos pela sessão. PKCE garante que só quem INICIOU o login
# (tem o code_verifier, guardado em cookie HttpOnly de 10 min) consegue trocar
# o código — um code interceptado sozinho não vale nada.
#
# Feito com chamadas HTTP diretas aos endpoints do GoTrue (não com internals do
# supabase-py) porque o client Python guarda o verifier em memória do processo,
# o que não sobrevive entre as duas requisições deste fluxo.

OAUTH_VERIFIER_COOKIE = "oauth_code_verifier"


def _app_base_url(request: Request) -> str:
    """A URL pública da app, para montar o redirect_to do OAuth.

    Atrás do proxy TLS do host (Render etc.) o request chega como http;
    em produção forçamos https para o callback registrado bater.
    """
    base = str(request.base_url).rstrip("/")
    if not settings.is_dev and base.startswith("http://"):
        base = "https://" + base[len("http://"):]
    return base


@router.get("/google")
async def google_login(request: Request):
    """Inicia o login com Google: gera o par PKCE e manda pro Supabase."""
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    params = urlencode(
        {
            "provider": "google",
            "redirect_to": f"{_app_base_url(request)}/auth/callback",
            "code_challenge": challenge,
            "code_challenge_method": "s256",
        }
    )
    response = RedirectResponse(
        url=f"{settings.supabase_url}/auth/v1/authorize?{params}", status_code=303
    )
    response.set_cookie(
        OAUTH_VERIFIER_COOKIE,
        verifier,
        httponly=True,
        samesite="lax",  # Lax é enviado na navegação top-level de volta do Google
        secure=not settings.is_dev,
        max_age=600,
        path="/auth",
    )
    return response


def _exchange_code(code: str, verifier: str) -> dict:
    """Troca o authorization code + PKCE verifier por uma sessão no GoTrue.

    Síncrono de propósito (o caller usa threadpool, como as demais chamadas
    Supabase). Levanta para qualquer resposta não-2xx.
    """
    resp = httpx.post(
        f"{settings.supabase_url}/auth/v1/token?grant_type=pkce",
        json={"auth_code": code, "code_verifier": verifier},
        headers={"apikey": settings.supabase_anon_key},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json()


@router.get("/callback")
async def google_callback(request: Request):
    """Volta do Google/Supabase: troca o código pela sessão e loga o usuário.

    O get_current_tenant já faz get-or-create do tenant a partir do token, então
    um usuário Google novo ganha sua linha em `tenants` no primeiro acesso ao
    dashboard — mesmo caminho do cadastro por e-mail.
    """
    def _fail(message: str, status_code: int = 400):
        resp = templates.TemplateResponse(
            request, "login.html", {"error": message}, status_code=status_code
        )
        resp.delete_cookie(OAUTH_VERIFIER_COOKIE, path="/auth")
        return resp

    if request.query_params.get("error") or request.query_params.get("error_description"):
        # Log sem PII: o error_description do provedor não carrega dados do usuário.
        logger.warning(
            "OAuth cancelado/recusado pelo provedor: %s",
            request.query_params.get("error_description"),
        )
        return _fail("O login com Google foi cancelado ou não pôde ser concluído. Tente de novo.")

    code = request.query_params.get("code")
    if not code:
        return _fail("Não recebemos a confirmação do Google. Tente entrar novamente.")

    verifier = request.cookies.get(OAUTH_VERIFIER_COOKIE)
    if not verifier:
        return _fail("O login demorou demais ou foi aberto em outro navegador. Tente de novo.")

    try:
        session = await run_in_threadpool(_exchange_code, code, verifier)
    except Exception:
        logger.warning("Falha na troca do código OAuth por sessão.", exc_info=True)
        return _fail("Não foi possível concluir o login com Google. Tente novamente.", 502)

    access_token = session.get("access_token")
    if not access_token:
        logger.warning("Resposta do OAuth sem access_token.")
        return _fail("Não foi possível concluir o login com Google. Tente novamente.", 502)

    redirect = RedirectResponse(url="/dashboard", status_code=303)
    _set_access_cookie(redirect, access_token, session.get("expires_in"))
    redirect.delete_cookie(OAUTH_VERIFIER_COOKIE, path="/auth")
    return redirect


def _revoke_session(token: str) -> None:
    """Revoke the session on the Supabase side (kills the refresh tokens too).

    Uses the admin API (service key) so a stolen token stops working the moment
    the user logs out — clearing cookies alone would leave it valid until expiry.
    Runs sync; the caller wraps it in a threadpool.
    """
    from supabase import create_client

    supabase = create_client(settings.supabase_url, settings.supabase_service_key)
    supabase.auth.admin.sign_out(token)


@router.post("/logout")
async def logout(request: Request):
    """Logout: revoke the session server-side, clear cookies, back to login.

    POST (not GET) on purpose: SameSite=Lax blocks cross-site POSTs, so an
    external page can't force-logout our users via a crafted link.
    """
    token = request.cookies.get(ACCESS_TOKEN_COOKIE)
    if token:
        try:
            await run_in_threadpool(_revoke_session, token)
        except Exception:
            # Revocation is best-effort: an expired/garbage token or a Supabase
            # hiccup must never keep the user from logging out locally.
            logger.warning("Falha ao revogar a sessão no logout.", exc_info=True)

    response = RedirectResponse(url="/", status_code=303)
    # Limpa os cookies de sessão
    response.delete_cookie(ACCESS_TOKEN_COOKIE, path="/")
    response.delete_cookie(REFRESH_TOKEN_COOKIE, path="/")
    return response
