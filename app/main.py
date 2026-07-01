"""FastAPI entry point — the "front door" of the SaaS.

This file wires everything together: templates, static files, routers, and
the database lifecycle. Run it with:

    uvicorn app.main:app --reload
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_tenant, get_db
from app.models import MLModel, Score, Tenant

APP_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic.

    Think of this as opening and closing the restaurant:
    - On startup: connect to DB, check everything works
    - On shutdown: close connections cleanly
    """
    # startup
    print("Leadlens starting up...")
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
    context = {"request": request}
    if signup_success:
        context["success"] = "Conta criada com sucesso! Faça login."
    return templates.TemplateResponse("login.html", context)


@app.get("/cadastro")
async def signup_page(request: Request):
    return templates.TemplateResponse("signup.html", {"request": request})


@app.post("/cadastro")
async def signup(request: Request):
    """Handle signup via form."""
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
            "signup.html",
            {"request": request, "error": "Não foi possível criar a conta. Verifique os dados e tente novamente."},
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
        "dashboard.html",
        {
            "request": request,
            "tenant": tenant,
            "saved": saved,
            "treinando": treinando,
            "apagado": apagado,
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
