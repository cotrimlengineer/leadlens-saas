"""Settings — all config comes from .env, validated by Pydantic.

Never hardcode keys, URLs, or secrets in code. If it changes per environment,
it lives here.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Supabase
    supabase_url: str
    supabase_anon_key: str
    supabase_service_key: str

    # Database
    database_url: str

    # Gemini (opcional — só necessário para explicações em linguagem natural)
    gemini_api_key: str = ""

    # Mercado Pago (optional until billing is implemented)
    mp_access_token: str = ""

    # App
    secret_key: str
    # Fail-closed: se ninguém disser o contrário, assume produção. Assim um
    # deploy sem ENVIRONMENT setado sai com cookies Secure + HSTS ligados;
    # o dev local liga o modo development explicitamente no .env.
    environment: str = "production"

    @property
    def is_dev(self) -> bool:
        return self.environment == "development"


@lru_cache
def get_settings() -> Settings:
    return Settings()
