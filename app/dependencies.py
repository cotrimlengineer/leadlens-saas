"""Shared FastAPI dependencies.

This is where routes get the two things almost every page needs:
  - `get_db`     → a database session for this request
  - `get_current_tenant` → WHO is making the request (the logged-in customer)

`get_current_tenant` is the heart of multi-tenancy: it turns the Supabase session
cookie into a `Tenant` row from our own database. Every protected route depends on
it, and uses the returned `tenant.id` in every query's `WHERE tenant_id = ...`.
"""
from fastapi import Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db  # re-exported here so routes import both from one place
from app.models import Tenant

__all__ = ["get_db", "get_current_tenant", "ACCESS_TOKEN_COOKIE", "REFRESH_TOKEN_COOKIE"]

settings = get_settings()

# Cookie names where we stash the Supabase session after login.
ACCESS_TOKEN_COOKIE = "sb_access_token"
REFRESH_TOKEN_COOKIE = "sb_refresh_token"


def _validate_token(token: str):
    """Ask Supabase whether this access token is valid and whose it is.

    Runs the (synchronous) Supabase client. The caller wraps this in a threadpool
    so it doesn't block the async event loop.
    """
    from supabase import create_client

    supabase = create_client(settings.supabase_url, settings.supabase_anon_key)
    return supabase.auth.get_user(token)


async def get_current_tenant(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Tenant:
    """Resolve the logged-in customer (Tenant) from the session cookie.

    Flow:
      1. Read the access token from the cookie. No cookie → 401 (not logged in).
      2. Validate it with Supabase and get the user (id + email).
      3. Find the Tenant with that supabase_id, or create it on first visit.

    A 401 raised here is caught by an exception handler in main.py that redirects
    the browser to the login page.
    """
    token = request.cookies.get(ACCESS_TOKEN_COOKIE)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Não autenticado")

    try:
        user_response = await run_in_threadpool(_validate_token, token)
    except Exception:
        # Network error or rejected token — treat as not authenticated.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Sessão inválida ou expirada"
        )

    user = getattr(user_response, "user", None)
    if user is None or not getattr(user, "id", None):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Sessão inválida ou expirada"
        )

    # get-or-create: the Supabase user exists in Auth, but we also need a row in our
    # own `tenants` table. Create it the first time this user shows up.
    result = await db.execute(select(Tenant).where(Tenant.supabase_id == user.id))
    tenant = result.scalar_one_or_none()
    if tenant is None:
        email = user.email or ""
        name = email.split("@")[0] if email else "Conta"
        tenant = Tenant(name=name, email=email, supabase_id=user.id)
        db.add(tenant)
        try:
            await db.flush()   # assigns tenant.id without ending the transaction
        except IntegrityError:
            # Two first-visit requests raced; the other one won the unique
            # constraint on supabase_id. Use the row it created.
            await db.rollback()
            result = await db.execute(select(Tenant).where(Tenant.supabase_id == user.id))
            tenant = result.scalar_one_or_none()
            if tenant is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail="Sessão inválida ou expirada"
                )
            return tenant
        await db.refresh(tenant)
    return tenant
