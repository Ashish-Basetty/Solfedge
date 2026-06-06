"""Database engine + session management.

Lazily built from :func:`solfedge.app.config.get_settings` so tests can point
``SOLFEDGE_DATABASE_URL`` at a temp SQLite file before the engine is created.
"""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings
from .models import Base


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    url = get_settings().database_url
    # check_same_thread=False: the threaded job queue touches the DB from a
    # worker thread. SQLite-only arg; harmless to gate on the URL scheme.
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


@lru_cache(maxsize=1)
def get_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)


def new_session() -> Session:
    """Create a fresh session (caller owns its lifecycle)."""
    return get_sessionmaker()()


def init_db() -> None:
    """Create tables if missing."""
    Base.metadata.create_all(get_engine())


def reset_caches() -> None:
    """Drop cached engine/sessionmaker — used by tests between configs."""
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
