from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IB_", env_file=".env", extra="ignore")

    database_url: str
    admin_password: str
    off_user_agent: str
    site_url: str
    haiku_model_id: str = "claude-haiku-5-5"
    sonnet_model_id: str = "claude-sonnet-5-5"
    # The live ingredient-research model (scans, retry-pending, `ib research`, backfill-labels) and
    # the primary model of `ib seed`. Owner switched it from gpt-6-luna to Claude Haiku on
    # 2026-12-01 (after the label-reading comparison); the label reader uses Haiku too.
    # A gpt-* id needs OPENAI_API_KEY, a claude-* id ANTHROPIC_API_KEY.
    research_model: str = "claude-haiku-5-5"
    # The second model `ib seed` asks about every name; disagreements go on the admin review list.
    # A different family from research_model, so the second opinion is independent.
    seed_second_model: str = "gpt-6-luna"
    # Code checks on every production research draft (checks.py, the eval-feedback experiment):
    # "off" none; "shadow" check and trace only; "retry" one retry with the failures, and a draft
    # that still fails goes on the admin review list.
    research_checks: Literal["off", "shadow", "retry"] = "shadow"
    # (input, output) USD per million tokens; Claude and OpenAI API list prices.
    prices_per_mtok: dict[str, tuple[float, float]] = {
        "claude-haiku-5-5": (0.10, 0.50),
        "claude-sonnet-5-5": (2.0, 10.0),
        # gpt-6-luna is seeding's second opinion; gpt-6-sol and jev-latest are benchmark-only.
        "gpt-6-luna": (0.10, 0.50),
        "gpt-6-sol": (2.0, 10.0),
        "jev-latest": (0.042, 0.0),
    }
    # Used by ib benchmark: the OpenAI matches of the Claude price tiers, and JEV.
    openai_cheap_model_id: str = "gpt-6-luna"
    openai_strong_model_id: str = "gpt-6-sol"
    jev_model_id: str = "jev-latest"
    jev_yes_threshold: float = 0.7  # a Noul at or above this reads as yes
    jev_no_threshold: float = 0.3  # a Noul at or below this reads as no; between is unsure
    daily_ai_budget_usd: float = 2.0
    llm_timeout_s: float = 60.0
    # OpenAI reasoning calls run longer than Claude's (retry-pending, seeding, `ib research`).
    openai_llm_timeout_s: float = 240.0
    llm_max_retries: int = 2
    vector_accept: float = 0.96
    vector_borderline: float = 0.80
    refresh_days: int = 90
    # Label photos (shoppers adding unknown products): the model that reads the cropped photos,
    # and the limits around it. Photos are never stored.
    label_model: str = "claude-haiku-5-5"
    label_timeout_s: float = 30.0
    label_reads_per_hour: int = 6
    label_saves_per_day: int = 10
    # "Score it anyway" requests per shopper per day (for products we call not food).
    score_requests_per_day: int = 10
    # Allergen web checks (a shopper asks us to look for sources). Their spend is tracked on the
    # checks themselves, never in the scan research budget (daily_ai_budget_usd).
    allergen_check_model: str = "claude-haiku-5-5"
    allergen_check_max_searches: int = 5
    allergen_checks_per_client_per_day: int = 3
    allergen_checks_per_day: int = 30
    allergen_check_daily_usd: float = 2.0
    allergen_check_reuse_days: int = 30
    # Ingredient source web checks (which source material an ingredient comes from, per product).
    # Same pattern as allergen checks, with their own limits and their own daily dollar budget.
    source_check_model: str = "claude-haiku-5-5"
    source_check_max_searches: int = 5
    source_checks_per_client_per_day: int = 3
    source_checks_per_day: int = 30
    source_check_daily_usd: float = 2.0
    source_check_reuse_days: int = 30
    # Origin web checks (where a product is made and its ingredients grown). Same pattern again, with
    # their own limits and budget. Off by default (0 per day): not live until graded on a gold set.
    origin_check_model: str = "claude-haiku-5-5"
    origin_check_max_searches: int = 5
    origin_checks_per_client_per_day: int = 3
    origin_checks_per_day: int = 0
    origin_check_daily_usd: float = 2.0
    origin_check_reuse_days: int = 30
    # No-barcode products: how alike two ingredient-name sets must be (Jaccard) to ask "is it this one?"
    no_barcode_match_threshold: float = 0.8
    no_barcode_matches_per_hour: int = 30  # "Is it one of these?" pages per client
    label_max_files: int = 3
    label_max_file_bytes: int = 1_500_000
    label_max_request_bytes: int = 5_000_000
    label_max_form_bytes: int = 32_768  # the check form: fields plus the signed draft
    label_category_limit: int = 150  # categories offered to the label reader and the check page
    # Signs label drafts between reading and saving; unset: a random secret per process (drafts
    # then expire on restart).
    draft_secret: str | None = None
    # USDA FoodData Central (second product source). Unset key: FDC is never called.
    fdc_api_key: str | None = None
    fdc_timeout_s: float = 5.0  # total for one barcode lookup (all paddings tried)
    fdc_miss_ttl_s: float = 86_400.0  # a barcode USDA lacks is not asked about again for a day
    fdc_failure_pause_s: float = 60.0  # after an error or rate limit, FDC is skipped this long
    min_category_products: int = 30
    scan_rate_per_minute: int = 10
    # New LLM research inside one scan request; the rest is left pending for retry-pending.
    scan_max_new_research: int = 3
    scan_research_seconds: float = 20.0
    # The scan path's own research client: one attempt (no retries), cut off after this many seconds,
    # so a slow model cannot hold a visitor's request (and its DB connection) for minutes.
    scan_llm_timeout_s: float = 20.0
    # SQLAlchemy connection pool of the web app (db.session_scope).
    db_pool_size: int = 10
    db_max_overflow: int = 10
    db_pool_timeout_s: float = 10.0
    # Strict-Transport-Security max-age sent on every response (one year).
    hsts_max_age_s: int = 31_536_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
