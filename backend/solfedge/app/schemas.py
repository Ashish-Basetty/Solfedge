"""API request/response schemas (Pydantic)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from .models import Song, SongStatus
from .runtime import get_storage


class SongSummary(BaseModel):
    """List-view row for the song library."""

    id: str
    title: str
    status: SongStatus
    created_at: datetime
    error: str | None = None

    @classmethod
    def from_model(cls, song: Song) -> "SongSummary":
        return cls(
            id=song.id,
            title=song.title,
            status=song.status,
            created_at=song.created_at,
            error=song.error,
        )


class SongDetail(SongSummary):
    """Detail view: adds resolved stem URLs and (when READY) the notes payload."""

    vocals_url: str | None = None
    instrumental_url: str | None = None
    notes_url: str | None = None
    notes: dict[str, Any] | None = None

    @classmethod
    def from_model(cls, song: Song, *, include_notes: bool = True) -> "SongDetail":
        storage = get_storage()
        notes: dict[str, Any] | None = None
        if include_notes and song.notes_key and storage.exists(song.notes_key):
            import json

            notes = json.loads(storage.get(song.notes_key))
        return cls(
            id=song.id,
            title=song.title,
            status=song.status,
            created_at=song.created_at,
            error=song.error,
            vocals_url=storage.url(song.vocals_key) if song.vocals_key else None,
            instrumental_url=(
                storage.url(song.instrumental_key) if song.instrumental_key else None
            ),
            notes_url=storage.url(song.notes_key) if song.notes_key else None,
            notes=notes,
        )
