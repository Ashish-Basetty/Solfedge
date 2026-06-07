"""Shared test fixtures: synthetic melodies generated on the fly (no downloads)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from solfedge.notes import midi_to_hz

SR = 22050


def synth_melody(midis_durations, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    """Render a sequence of ``(midi, duration_s)`` segments to a mono waveform.

    A short raised-cosine fade per segment avoids click transients that would
    otherwise add spurious onset frames. ``midi=None`` produces silence (a rest).
    """
    chunks = []
    for midi, dur in midis_durations:
        n = int(round(dur * sr))
        if midi is None:
            chunks.append(np.zeros(n, dtype=np.float32))
            continue
        t = np.arange(n) / sr
        wave = amp * np.sin(2 * np.pi * float(midi_to_hz(midi)) * t)
        fade = min(int(0.01 * sr), n // 2)
        if fade:
            env = np.ones(n)
            ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
            env[:fade] = ramp
            env[-fade:] = ramp[::-1]
            wave *= env
        chunks.append(wave.astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


@pytest.fixture(scope="session")
def sr() -> int:
    return SR


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """A TestClient backed by an isolated temp data dir + inline job queue.

    Inline jobs make processing run synchronously inside the upload request, so
    tests can monkeypatch ``solfedge.app.processing.separate`` / ``extract_f0``
    and observe READY/FAILED deterministically without threads or heavy deps.
    """
    monkeypatch.setenv("SOLFEDGE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SOLFEDGE_INLINE_JOBS", "1")
    monkeypatch.delenv("SOLFEDGE_DATABASE_URL", raising=False)
    monkeypatch.delenv("SOLFEDGE_SKIP_SEPARATION", raising=False)

    from solfedge.app import config, db, runtime

    config.get_settings.cache_clear()
    db.reset_caches()
    runtime.reset_caches()

    from fastapi.testclient import TestClient

    from solfedge.app.main import create_app

    with TestClient(create_app()) as client:
        yield client

    # Leave caches clean for the next test/config.
    config.get_settings.cache_clear()
    db.reset_caches()
    runtime.reset_caches()


@pytest.fixture(scope="session")
def cmaj_triad_wav(tmp_path_factory) -> Path:
    """A C4-E4-G4 melody written to a WAV file (the canonical M0 fixture)."""
    y = synth_melody([(60, 0.5), (64, 0.5), (67, 0.5)])
    path = tmp_path_factory.mktemp("fixtures") / "cmaj_triad.wav"
    sf.write(path, y, SR)
    return path
