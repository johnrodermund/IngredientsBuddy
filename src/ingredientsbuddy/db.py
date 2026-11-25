from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from ingredientsbuddy.config import get_settings


def make_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)


# Unbound factory; the engine is bound lazily on first use so importing
# this module never needs settings.
SessionLocal = sessionmaker(expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    if SessionLocal.kw.get("bind") is None:
        SessionLocal.configure(bind=make_engine(get_settings().database_url))
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
