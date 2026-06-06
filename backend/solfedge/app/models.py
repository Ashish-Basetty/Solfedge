"""Database models (SQLAlchemy 2.0 declarative)."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Enum, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class SongStatus(str, enum.Enum):
    PENDING = "PENDING"        # uploaded, queued for processing
    PROCESSING = "PROCESSING"  # worker is separating / extracting
    READY = "READY"            # stems + notes.json available
    FAILED = "FAILED"          # processing errored (see `error`)


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Song(Base):
    """An uploaded track and its processing artifacts.

    Stem/notes columns hold *storage keys* (see :mod:`solfedge.app.storage`),
    not URLs — the API resolves keys to URLs at response time.
    """

    __tablename__ = "songs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[SongStatus] = mapped_column(
        Enum(SongStatus), nullable=False, default=SongStatus.PENDING
    )

    original_key: Mapped[str | None] = mapped_column(String, nullable=True)
    vocals_key: Mapped[str | None] = mapped_column(String, nullable=True)
    instrumental_key: Mapped[str | None] = mapped_column(String, nullable=True)
    notes_key: Mapped[str | None] = mapped_column(String, nullable=True)

    error: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, nullable=False
    )
