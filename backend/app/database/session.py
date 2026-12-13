"""SQLAlchemy engine/session setup for SQLite."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def init_engine(url: str) -> Engine:
    """(Re)create the engine. Called at startup and by tests."""
    global _engine, _SessionLocal
    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    _engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})

    if url.startswith("sqlite"):
        @event.listens_for(_engine, "connect")
        def _fk_on(dbapi_conn, _):  # enforce ON DELETE CASCADE in SQLite
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    from app.models import report  # noqa: F401  (register tables)

    Base.metadata.create_all(_engine)
    _migrate(_engine)
    return _engine


def _migrate(engine: Engine) -> None:
    """Additive, idempotent schema upgrades for databases created by earlier versions (SQLite has no
    ALTER-on-create_all). Existing rows are kept; new columns are NULL for them."""
    from sqlalchemy import inspect, text

    added = {"detections": {"raw_confidence": "FLOAT"}}
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, cols in added.items():
            if not insp.has_table(table):
                continue
            have = {c["name"] for c in insp.get_columns(table)}
            for col, typ in cols.items():
                if col not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {typ}"))


def get_engine() -> Engine:
    assert _engine is not None, "init_engine() not called"
    return _engine


def get_db() -> Iterator[Session]:
    assert _SessionLocal is not None, "init_engine() not called"
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
