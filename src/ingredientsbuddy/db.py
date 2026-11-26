from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from ingredientsbuddy.config import Settings, get_settings


def make_engine(url: str, settings: Settings) -> Engine:
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_s,
    )


# Unbound factory; the engine is bound lazily on first use so importing
# this module never needs settings.
SessionLocal = sessionmaker(expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    if SessionLocal.kw.get("bind") is None:
        settings = get_settings()
        SessionLocal.configure(bind=make_engine(settings.database_url, settings))
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
