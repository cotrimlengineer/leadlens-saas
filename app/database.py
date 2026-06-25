"""Database connection — async SQLAlchemy engine + session factory.

The session is what you use to talk to the database. Think of it as opening a
"conversation" with PostgreSQL: you ask things (queries), tell it to save things
(commits), and close when you're done.
"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings

settings = get_settings()

# The engine is the connection pool — it manages how many "conversations" can
# happen at the same time. You create it once, at startup.
engine = create_async_engine(
    settings.database_url,
    echo=settings.is_dev,  # prints SQL in dev mode so you can see what's happening
    pool_pre_ping=True,     # checks if connection is alive before using it
)

# The session factory creates individual sessions. Each request gets its own.
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db():
    """FastAPI dependency — gives each request its own database session.

    Usage in a route:
        @router.get("/something")
        async def my_route(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
