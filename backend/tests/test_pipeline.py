"""End-to-end pipeline tests and the Demucs-wrapper interface (mocked)."""

import json

import pytest

from solfedge.pipeline import main, run
from solfedge.separation import SeparationUnavailable, resolve_device, separate


def test_end_to_end_triad(cmaj_triad_wav, tmp_path):
    out = tmp_path / "out"
    payload = run(str(cmaj_triad_wav), str(out), skip_separation=True, plot=True)

    assert [n["midi"] for n in payload["notes"]] == [60, 64, 67]
    assert (out / "notes.json").exists()
    assert (out / "plot.png").exists()

    # Schema sanity.
    on_disk = json.loads((out / "notes.json").read_text())
    assert on_disk["sample_rate"] > 0
    assert on_disk["frames"] and {"t", "f0_hz", "conf"} <= on_disk["frames"][0].keys()
    assert {"start", "end", "midi", "freq_hz", "conf"} <= on_disk["notes"][0].keys()
    # Notes are ordered and non-overlapping.
    notes = on_disk["notes"]
    assert all(notes[i]["end"] <= notes[i + 1]["start"] + 0.05 for i in range(len(notes) - 1))


def test_cli_smoke(cmaj_triad_wav, tmp_path, capsys):
    rc = main([str(cmaj_triad_wav), "--out", str(tmp_path / "cli"), "--skip-separation"])
    assert rc == 0
    assert "wrote 3 notes" in capsys.readouterr().out


def test_resolve_device(monkeypatch):
    monkeypatch.delenv("SOLFEDGE_DEVICE", raising=False)
    assert resolve_device() == "cpu"
    assert resolve_device("cuda") == "cuda"
    monkeypatch.setenv("SOLFEDGE_DEVICE", "cuda")
    assert resolve_device() == "cuda"


def test_separate_unavailable_without_demucs(tmp_path):
    # Demucs/torch are not installed in this environment → clear, typed failure.
    pytest.importorskip  # noqa: B018 - kept explicit; we expect the import to fail below
    try:
        import demucs  # noqa: F401

        pytest.skip("demucs installed; interface-unavailable path not exercisable here")
    except ImportError:
        pass
    with pytest.raises(SeparationUnavailable):
        separate("nonexistent.wav", str(tmp_path))


def test_run_propagates_separation_unavailable(tmp_path, monkeypatch):
    import solfedge.pipeline as pipeline

    def boom(*a, **k):
        raise SeparationUnavailable("blocked")

    monkeypatch.setattr(pipeline, "separate", boom)
    with pytest.raises(SeparationUnavailable):
        run("song.mp3", str(tmp_path / "o"), skip_separation=False)
