"""Authentication routes — login, signup, logout via Supabase."""
import logging
from fastapi import APIRouter, Request, HTTPException, status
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


def _set_session_cookies(response, session) -> None:
    """Store the Supabase session in HttpOnly cookies.

    HttpOnly means JavaScript can't read them — protects the token from XSS.
    `secure=True` (only over HTTPS) in production; off in dev so localhost works.
    """
    secure = not settings.is_dev
    response.set_cookie(
        ACCESS_TOKEN_COOKIE,
        session.access_token,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=getattr(session, "expires_in", None) or 3600,
        path="/",
    )
    if getattr(session, "refresh_token", None):
        response.set_cookie(
            REFRESH_TOKEN_COOKIE,
            session.refresh_token,
            httponly=True,
            samesite="lax",
            secure=secure,
            max_age=60 * 60 * 24 * 30,  # 30 days
            path="/",
        )


@router.post("/login")
async def login(request: Request):
    """Handle email/password login."""
    form_data = await request.form()
    email = form_data.get("email")
    password = form_data.get("password")

    if not email or not password:
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Email e senha são obrigatórios"},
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
            "login.html",
            {"request": request, "error": "Não foi possível entrar. Verifique seu e-mail e senha e tente novamente."},
            status_code=401,
        )


@router.get("/signup")
async def signup_page(request: Request):
    """Show signup page."""
    return templates.TemplateResponse("signup.html", {"request": request})


@router.post("/signup")
async def signup(request: Request):
    """Handle email/password signup."""
    form_data = await request.form()
    email = form_data.get("email")
    password = form_data.get("password")
    password_confirm = form_data.get("password_confirm")

    if not email or not password or not password_confirm:
        return templates.TemplateResponse(
            "signup.html",
            {"request": request, "error": "Todos os campos são obrigatórios"},
            status_code=400,
        )

    if password != password_confirm:
        return templates.TemplateResponse(
            "signup.html",
            {"request": request, "error": "As senhas não correspondem"},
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
            "signup.html",
            {"request": request, "error": "Não foi possível criar a conta. Verifique os dados e tente novamente."},
            status_code=400,
        )


@router.get("/logout")
async def logout(request: Request):
    """Logout and redirect to login."""
    try:
        from supabase import create_client
        supabase = create_client(settings.supabase_url, settings.supabase_anon_key)
        supabase.auth.sign_out()
    except:
        pass

    response = RedirectResponse(url="/", status_code=302)
    # Limpa os cookies de sessão
    response.delete_cookie(ACCESS_TOKEN_COOKIE, path="/")
    response.delete_cookie(REFRESH_TOKEN_COOKIE, path="/")
    return response
