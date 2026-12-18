"""Portable SQLAlchemy engine and session configuration (SQLite & PostgreSQL)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import settings


class Base(DeclarativeBase):
    """Shared declarative base for all SQLAlchemy ORM models."""


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured appropriately for SQLite or PostgreSQL."""
    url_str = database_url or settings.database_url
    parsed = make_url(url_str)
    is_sqlite = parsed.drivername.startswith("sqlite")

    kwargs: dict[str, Any] = {}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
        if parsed.database in (None, "", ":memory:"):
            kwargs["poolclass"] = StaticPool
        else:
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    else:
        kwargs["pool_pre_ping"] = True

    db_engine = create_engine(url_str, **kwargs)
    if is_sqlite:
        event.listen(db_engine, "connect", _enable_sqlite_foreign_keys)
    return db_engine


def build_session_factory(bind_engine: Engine) -> sessionmaker[Session]:
    """Create a reusable SQLAlchemy session factory bound to an engine."""
    return sessionmaker(
        bind=bind_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


engine = build_engine()
SessionLocal = build_session_factory(engine)


def get_db() -> Iterator[Session]:
    """Yield a scoped database session for FastAPI dependencies."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
