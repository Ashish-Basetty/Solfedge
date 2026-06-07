"""The processing job: uploaded audio → stems + ``notes.json``.

Wraps the M0 offline library (``separate`` → ``extract_f0`` → ``build_notes_json``)
and records progress on the :class:`~solfedge.app.models.Song` row. Runs in a
background worker thread (see :mod:`solfedge.app.jobs`), so it owns its own DB
session and never touches request state.

The library functions are imported at module level so tests can monkeypatch
``solfedge.app.processing.separate`` / ``.extract_f0`` and avoid the heavy deps.
"""

from __future__ import annotations

import json
import logging

from ..pipeline import build_notes_json
from ..pitch_offline import extract_f0
from ..separation import SeparationUnavailable, separate
from .config import get_settings
from .db import new_session
from .models import Song, SongStatus
from .runtime import get_storage

log = logging.getLogger(__name__)


def process_song(song_id: str) -> None:
    """Separate, extract the target melody, and store the results for ``song_id``.

    Idempotent w.r.t. status: sets PROCESSING → READY, or FAILED (with the error
    message recorded on the row) on any failure.
    """
    settings = get_settings()
    storage = get_storage()
    session = new_session()
    try:
        song = session.get(Song, song_id)
        if song is None:  # pragma: no cover - defensive
            log.warning("process_song: unknown song %s", song_id)
            return

        song.status = SongStatus.PROCESSING
        session.commit()

        original_path = storage.path_for(song.original_key)
        out_dir = storage.path_for(song_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        if settings.skip_separation:
            # Degraded local mode: no Demucs. Treat the upload as the vocal stem
            # and reuse it as the "instrumental" so playback still has audio.
            vocals_path = original_path
            song.vocals_key = song.original_key
            song.instrumental_key = song.original_key
        else:
            stems = separate(str(original_path), str(out_dir))
            vocals_path = stems["vocals_path"]
            song.vocals_key = f"{song_id}/vocals.wav"
            song.instrumental_key = f"{song_id}/instrumental.wav"

        frames = extract_f0(str(vocals_path))
        payload = build_notes_json(frames)
        notes_key = f"{song_id}/notes.json"
        storage.put(notes_key, json.dumps(payload).encode("utf-8"))
        song.notes_key = notes_key

        song.status = SongStatus.READY
        song.error = None
        session.commit()
        log.info("processed song %s: %d notes", song_id, len(payload["notes"]))

    except SeparationUnavailable as exc:
        _mark_failed(session, song_id, f"separation unavailable: {exc}")
    except Exception as exc:  # noqa: BLE001 - record any failure on the row
        log.exception("processing failed for song %s", song_id)
        _mark_failed(session, song_id, str(exc))
    finally:
        session.close()


def _mark_failed(session, song_id: str, message: str) -> None:
    song = session.get(Song, song_id)
    if song is not None:
        song.status = SongStatus.FAILED
        song.error = message
        session.commit()
