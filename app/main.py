"""FastAPI entry point — the "front door" of the SaaS.

This file wires everything together: templates, static files, routers, and
the database lifecycle. Run it with:

    uvicorn app.main:app --reload
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.dependencies import get_current_tenant, get_db
from app.models import Dataset, MLModel, Score, Tenant
from app.ratelimit import limiter
from engine.llm import configure_llm
from engine.recommendations import recommend_action

APP_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic.

    Think of this as opening and closing the restaurant:
    - On startup: connect to DB, check everything works
    - On shutdown: close connections cleanly
    """
    # startup
    print("Leadlens starting up...")
    # Liga o Gemini se houver chave no .env; sem chave, tudo segue por regras.
    configure_llm(settings.gemini_api_key)
    yield
    # shutdown
    print("Leadlens shutting down...")


app = FastAPI(
    title="Leadlens",
    description="Lead scoring com explicabilidade para o mercado brasileiro",
    version="0.1.0",
    lifespan=lifespan,
)

# Static files (CSS, images, JS if any)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")

# Jinja2 templates — this is what renders the HTML pages
templates = Jinja2Templates(directory=APP_DIR / "templates")


# --- Security headers on every response ---
# The pages show lead PII, so we lock down what browsers may do with them:
# no framing (clickjacking), no MIME sniffing, scripts/styles only from us and
# the few CDNs we actually use, forms only submit to ourselves.
_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Content-Security-Policy", _CSP)
    if not settings.is_dev:
        # Only meaningful over HTTPS; skipped in dev so localhost isn't pinned.
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
    return response


# --- CSRF: enforce same-origin on state-changing requests ---
# First layer is SameSite=Lax on the session cookie; this is the second.
# Browsers attach Sec-Fetch-Site and/or Origin to unsafe methods — a POST
# forged from another site arrives as "cross-site" / mismatched Origin and is
# rejected before any handler runs. Requests without browser markers (curl,
# tests, monitors) pass: CSRF is a browser-only attack — outside a browser the
# session cookie wouldn't be attached in the first place.

_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

_CSRF_BLOCKED_HTML = (
    "<div style='font-family:sans-serif;padding:2rem'>"
    "Requisição bloqueada por segurança (origem cruzada). "
    "Abra o Leadlens diretamente e tente novamente.</div>"
)


def _is_cross_site(request: Request) -> bool:
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None:
        # "same-origin" / "same-site" / "none" (navegação direta) são legítimos.
        return fetch_site == "cross-site"
    origin = request.headers.get("origin")
    if origin:
        if origin == "null":  # sandbox/redirect opaco: sem como verificar, bloqueia
            return True
        return urlparse(origin).netloc.lower() != (request.headers.get("host") or "").lower()
    return False


@app.middleware("http")
async def csrf_same_origin(request: Request, call_next):
    if request.method in _UNSAFE_METHODS and _is_cross_site(request):
        logger.warning(
            "POST cross-site bloqueado: path=%s origin=%s",
            request.url.path, request.headers.get("origin"),
        )
        return HTMLResponse(_CSRF_BLOCKED_HTML, status_code=403)
    return await call_next(request)


# --- Rate limiting nas rotas sensíveis ---
# (método, path) -> (máx. requisições, janela em segundos), por IP. Freia brute
# force de senha e abuso de upload/treino — os endpoints caros ou de credencial.

_RATE_RULES: dict[tuple[str, str], tuple[int, int]] = {
    ("POST", "/auth/login"): (5, 60),
    ("POST", "/auth/signup"): (5, 300),
    ("POST", "/cadastro"): (5, 300),
    ("POST", "/datasets/upload"): (10, 60),
    ("POST", "/datasets/demo"): (3, 60),
    ("POST", "/scoring/novos"): (10, 60),
}

_RATE_LIMITED_HTML = (
    "<div style='font-family:sans-serif;padding:2rem'>"
    "Muitas tentativas em pouco tempo. Aguarde um instante e tente de novo.</div>"
)


def _client_ip(request: Request) -> str:
    # Atrás do proxy do Render/host, o IP real vem no X-Forwarded-For (primeiro
    # valor). Direto (dev), é o peer da conexão. XFF é confiável apenas porque o
    # proxy da plataforma o define; não expor a app sem proxy em produção.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "desconhecido"


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    rule = _RATE_RULES.get((request.method, request.url.path))
    if rule is not None:
        max_requests, window = rule
        key = f"{request.url.path}|{_client_ip(request)}"
        if not limiter.allow(key, max_requests, window):
            logger.warning("Rate limit atingido: path=%s", request.url.path)
            return HTMLResponse(
                _RATE_LIMITED_HTML, status_code=429, headers={"Retry-After": str(window)}
            )
    return await call_next(request)


# --- Auth gate: a 401 from get_current_tenant means "not logged in" ---
async def _redirect_to_login(request: Request, exc):
    """Send unauthenticated users to the login page instead of showing a JSON 401."""
    if request.headers.get("HX-Request"):
        # For HTMX requests, the browser won't follow a 3xx — use HX-Redirect.
        resp = Response(status_code=204)
        resp.headers["HX-Redirect"] = "/"
        return resp
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


app.add_exception_handler(status.HTTP_401_UNAUTHORIZED, _redirect_to_login)


# --- Health check (always good to have) ---
@app.get("/health")
async def health():
    return {"status": "ok", "service": "leadlens"}


# --- Routers ---
from app.routers import auth, datasets, scoring

app.include_router(auth.router)
app.include_router(datasets.router)
app.include_router(scoring.router)


# --- Index route (login page) ---
@app.get("/")
async def index(request: Request):
    signup_success = request.query_params.get("signup_success")
    context = {}
    if signup_success:
        context["success"] = "Conta criada com sucesso! Faça login."
    return templates.TemplateResponse(request, "login.html", context)


@app.get("/cadastro")
async def signup_page(request: Request):
    return templates.TemplateResponse(request, "signup.html")


@app.post("/cadastro")
async def signup(request: Request):
    """Handle signup via form."""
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

        from app.config import get_settings
        settings = get_settings()
        supabase = create_client(settings.supabase_url, settings.supabase_anon_key)

        response = supabase.auth.sign_up({
            "email": email,
            "password": password,
        })

        # Redireciona com mensagem de sucesso
        from fastapi.responses import RedirectResponse
        response = RedirectResponse(url="/?signup_success=true", status_code=302)
        return response

    except Exception:
        # Generic message to the user; real reason stays in the server log (no PII).
        logger.warning("Falha no cadastro.", exc_info=True)
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "Não foi possível criar a conta. Verifique os dados e tente novamente."},
            status_code=400,
        )


# --- Dashboard (protected: requires a logged-in tenant) ---
@app.get("/dashboard")
async def dashboard(
    request: Request,
    tenant: Tenant = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
):
    saved = request.query_params.get("saved")
    treinando = request.query_params.get("treinando")  # the dataset_id being trained
    apagado = request.query_params.get("apagado")  # set after a "apagar tudo"

    # Whether ANY dataset exists — drives the onboarding checklist's first step.
    has_dataset = (
        await db.execute(
            select(func.count()).select_from(Dataset).where(Dataset.tenant_id == tenant.id)
        )
    ).scalar_one() > 0

    # Active model = the ready one we score with (drives the "Pontuar leads" panel).
    active_model = (
        await db.execute(
            select(MLModel).where(
                MLModel.tenant_id == tenant.id,
                MLModel.is_active.is_(True),
                MLModel.status == "ready",
            )
        )
    ).scalar_one_or_none()

    # If this tenant has already scored its leads, show them straight away.
    leads = None
    total = 0
    counts = {"hot": 0, "warm": 0, "cold": 0}
    global_drivers = []
    if active_model is not None:
        rows = (
            await db.execute(
                select(Score)
                .where(Score.tenant_id == tenant.id, Score.model_id == active_model.id)
                .order_by(Score.score.desc())
                .limit(50)
            )
        ).scalars().all()
        if rows:
            leads = [
                {
                    "lead_data": s.lead_data,
                    "score": s.score,
                    "label": s.label,
                    "top_drivers": (s.top_drivers or {}).get("drivers", []),
                    "recommendation": recommend_action(
                        score=s.score,
                        label=s.label,
                        top_drivers=(s.top_drivers or {}).get("drivers", []),
                    ),
                }
                for s in rows
            ]
            # Counts across ALL scores (not just the 50 shown), grouped by label.
            count_rows = (
                await db.execute(
                    select(Score.label, func.count())
                    .where(Score.tenant_id == tenant.id, Score.model_id == active_model.id)
                    .group_by(Score.label)
                )
            ).all()
            for label, n in count_rows:
                counts[label] = n
            total = sum(counts.values())
            global_drivers = (active_model.metrics or {}).get("global_drivers", [])

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "tenant": tenant,
            "saved": saved,
            "treinando": treinando,
            "apagado": apagado,
            "has_dataset": has_dataset,
            "active_model": active_model,
            "leads": leads,
            "total": total,
            "counts": counts,
            "global_drivers": global_drivers,
            "metrics": (active_model.metrics if active_model else {}) or {},
            "start_rank": 0,
            "next_offset": 50,
            "has_more": total > 50,
        },
    )
