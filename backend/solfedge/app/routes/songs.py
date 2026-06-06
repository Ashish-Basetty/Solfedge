"""Song endpoints: upload, list, detail (Stages 1 & 4)."""

from __future__ import annotations

import os
from typing import Iterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import new_session
from ..models import Song, SongStatus
from ..processing import process_song
from ..runtime import get_queue, get_storage
from ..schemas import SongDetail, SongSummary

router = APIRouter(prefix="/songs", tags=["songs"])

# Accepted upload extensions (content-type from browsers is unreliable).
_ALLOWED_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def get_db() -> Iterator[Session]:
    session = new_session()
    try:
        yield session
    finally:
        session.close()


@router.post("", response_model=SongDetail, status_code=201)
async def upload_song(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> SongDetail:
    """Accept an audio upload, persist it, and enqueue processing."""
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in _ALLOWED_EXT:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported file type {ext!r}; expected one of {sorted(_ALLOWED_EXT)}",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")

    song = Song(title=title or os.path.splitext(os.path.basename(filename))[0],
                status=SongStatus.PENDING)
    db.add(song)
    db.commit()  # assigns song.id

    original_key = f"{song.id}/original{ext}"
    get_storage().put(original_key, data)
    song.original_key = original_key
    db.commit()

    get_queue().enqueue(process_song, song.id)

    return SongDetail.from_model(song, include_notes=False)


@router.get("", response_model=list[SongSummary])
def list_songs(db: Session = Depends(get_db)) -> list[SongSummary]:
    songs = db.scalars(select(Song).order_by(Song.created_at.desc())).all()
    return [SongSummary.from_model(s) for s in songs]


@router.get("/{song_id}", response_model=SongDetail)
def get_song(song_id: str, db: Session = Depends(get_db)) -> SongDetail:
    song = db.get(Song, song_id)
    if song is None:
        raise HTTPException(status_code=404, detail="song not found")
    return SongDetail.from_model(song)
