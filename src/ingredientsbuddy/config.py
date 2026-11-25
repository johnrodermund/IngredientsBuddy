from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IB_", env_file=".env", extra="ignore")

    database_url: str
    admin_password: str
    off_user_agent: str
    site_url: str
    haiku_model_id: str = "claude-haiku-5-5"
    sonnet_model_id: str = "claude-sonnet-5-5"
    # (input, output) USD per million tokens; Claude API list prices.
    prices_per_mtok: dict[str, tuple[float, float]] = {
        "claude-haiku-5-5": (0.10, 0.50),
        "claude-sonnet-5-5": (2.0, 10.0),
    }
    daily_ai_budget_usd: float = 2.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2
    vector_accept: float = 0.96
    vector_borderline: float = 0.80
    refresh_days: int = 90
    min_category_products: int = 30
    scan_rate_per_minute: int = 10
    # New LLM research inside one scan request; the rest is left pending for retry-pending.
    scan_max_new_research: int = 3
    scan_research_seconds: float = 20.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
