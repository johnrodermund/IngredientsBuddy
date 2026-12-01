import os
from collections.abc import Iterator
from pathlib import Path

TEST_DB_URL = os.environ.get(
    "IB_TEST_DATABASE_URL", "postgresql+psycopg://ib:ib@localhost:5433/ingredientsbuddy_test"
)

# Set before anything reads settings. Tests never touch a developer's .env values.
os.environ["IB_DATABASE_URL"] = TEST_DB_URL
os.environ["IB_ADMIN_PASSWORD"] = "test-admin-password"
os.environ["IB_OFF_USER_AGENT"] = "IngredientsBuddy-test/0.1"
os.environ["IB_SITE_URL"] = "http://localhost"
# A developer's real USDA key must never reach a test: empty means FDC is off.
os.environ["IB_FDC_API_KEY"] = ""
# A developer's LANGSMITH_* (often set machine-wide) must not send test runs to LangSmith;
# tests/test_tracing.py turns tracing on itself, with a fake client.
os.environ["LANGSMITH_TRACING"] = "false"
# Fixture products have more than the production limit of 3 new ingredients; tests that
# check the per-request research limit set it back explicitly.
os.environ["IB_SCAN_MAX_NEW_RESEARCH"] = "100"

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import create_engine, make_url, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ingredientsbuddy.config import get_settings  # noqa: E402
from ingredientsbuddy.models import Base  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def require_test_database(url: str) -> None:
    """The session fixture TRUNCATEs every table: refuse any database not named *_test."""
    name = make_url(url).database or ""
    if not name.endswith("_test"):
        raise RuntimeError(f"refusing to use database {name!r}: its name must end in _test")


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def engine():
    require_test_database(TEST_DB_URL)
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL.replace("%", "%%"))
    command.upgrade(cfg, "head")
    eng = create_engine(TEST_DB_URL)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine) -> Iterator[Session]:
    with Session(engine) as s:
        yield s
        s.rollback()
    require_test_database(engine.url.render_as_string(hide_password=False))
    tables = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
