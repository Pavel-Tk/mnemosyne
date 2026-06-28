"""Service configuration (env-driven). These are deployment/infra settings.

NOTE: pipeline *behavior* knobs do NOT live here — they live in the tunable
parameter registry (service/params) so the external eval/tuning layer can adjust
them at runtime. This file only holds connection/identity settings.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MNEMOSYNE_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://mnemosyne:mnemosyne@localhost:5433/mnemosyne"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model_extractor: str = "openrouter/owl-alpha"
    model_evaluator: str = "openrouter/owl-alpha"
    model_consolidator: str = "openrouter/owl-alpha"

    embed_model: str = "BAAI/bge-small-en-v1.5"

    host: str = "127.0.0.1"
    port: int = 8077
    self_name: str = "user"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
