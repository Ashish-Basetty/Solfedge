"""API + processing-job integration tests.

Separation and f0 extraction are monkeypatched so the pipeline runs fast and
without Demucs/librosa; the real audio math is covered by the M0 tests.
"""

import numpy as np
import pytest

from solfedge.app import processing
from solfedge.pitch_offline import Frames


def _fake_separate(input_path, out_dir, device=None):
    """Stand-in for Demucs: write two empty stem files, return their paths."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocals.wav").write_bytes(b"RIFFfake")
    (out / "instrumental.wav").write_bytes(b"RIFFfake")
    return {
        "vocals_path": str(out / "vocals.wav"),
        "instrumental_path": str(out / "instrumental.wav"),
    }


def _fake_extract_f0(audio, *args, **kwargs):
    """Constant A4 (440 Hz) contour → segments to one MIDI-69 note."""
    n = 50
    times = np.arange(n) * 0.01
    f0 = np.full(n, 440.0)
    conf = np.full(n, 0.95)
    return Frames(sample_rate=22050, hop=220, times=times, f0_hz=f0, conf=conf)


def _upload(client, name="song.wav", data=b"RIFFdata", title=None):
    files = {"file": (name, data, "audio/wav")}
    payload = {"title": title} if title else {}
    return client.post("/songs", files=files, data=payload)


def test_upload_creates_pending(api_client, monkeypatch):
    monkeypatch.setattr(processing, "separate", _fake_separate)
    monkeypatch.setattr(processing, "extract_f0", _fake_extract_f0)

    resp = _upload(api_client, title="My Song")
    assert resp.status_code == 201
    body = resp.json()
    assert body["title"] == "My Song"
    # The created resource is reported as PENDING (processing ran on a separate
    # session); the GET below reflects the post-processing state.
    assert body["status"] == "PENDING"
    assert body["id"]


def test_upload_processes_to_ready(api_client, monkeypatch):
    monkeypatch.setattr(processing, "separate", _fake_separate)
    monkeypatch.setattr(processing, "extract_f0", _fake_extract_f0)

    song_id = _upload(api_client).json()["id"]

    detail = api_client.get(f"/songs/{song_id}").json()
    assert detail["status"] == "READY"
    assert detail["vocals_url"].endswith("/vocals.wav")
    assert detail["instrumental_url"].endswith("/instrumental.wav")
    assert detail["notes"] is not None
    # The constant 440 Hz contour yields at least one A4 (MIDI 69) note.
    midis = [n["midi"] for n in detail["notes"]["notes"]]
    assert 69 in midis


def test_separation_failure_marks_failed(api_client, monkeypatch):
    from solfedge.separation import SeparationUnavailable

    def _boom(*a, **k):
        raise SeparationUnavailable("weights unreachable")

    monkeypatch.setattr(processing, "separate", _boom)
    monkeypatch.setattr(processing, "extract_f0", _fake_extract_f0)

    song_id = _upload(api_client).json()["id"]
    detail = api_client.get(f"/songs/{song_id}").json()
    assert detail["status"] == "FAILED"
    assert "weights unreachable" in detail["error"]


def test_skip_separation_uses_original_stem(api_client, monkeypatch):
    from solfedge.app import config

    monkeypatch.setenv("SOLFEDGE_SKIP_SEPARATION", "1")
    config.get_settings.cache_clear()  # re-read the flag; data dir is unchanged
    monkeypatch.setattr(processing, "extract_f0", _fake_extract_f0)
    # No separate() needed; if it were called this would error.
    monkeypatch.setattr(processing, "separate", lambda *a, **k: pytest.fail("separate called"))

    song_id = _upload(api_client).json()["id"]
    detail = api_client.get(f"/songs/{song_id}").json()
    assert detail["status"] == "READY"
    # Degraded mode reuses the original as both stems.
    assert detail["vocals_url"] == detail["instrumental_url"]


def test_list_orders_and_returns_summaries(api_client, monkeypatch):
    monkeypatch.setattr(processing, "separate", _fake_separate)
    monkeypatch.setattr(processing, "extract_f0", _fake_extract_f0)

    _upload(api_client, name="a.wav", title="A")
    _upload(api_client, name="b.wav", title="B")

    rows = api_client.get("/songs").json()
    assert [r["title"] for r in rows[:2]] == ["B", "A"]  # newest first


def test_unsupported_type_rejected(api_client):
    resp = _upload(api_client, name="notes.txt", data=b"hi")
    assert resp.status_code == 415


def test_empty_upload_rejected(api_client):
    resp = _upload(api_client, data=b"")
    assert resp.status_code == 400


def test_missing_song_404(api_client):
    assert api_client.get("/songs/does-not-exist").status_code == 404
