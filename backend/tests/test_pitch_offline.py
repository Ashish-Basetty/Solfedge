"""Tests for offline f0 extraction — real pYIN runs on synthetic signals."""

import numpy as np
import pytest

from solfedge.notes import hz_to_midi, midi_to_hz
from solfedge.pitch_offline import Frames, extract_f0
from tests.conftest import SR, synth_melody


def _voiced_median_hz(frames: Frames) -> float:
    f = frames.f0_hz[np.isfinite(frames.f0_hz) & (frames.conf >= 0.5)]
    assert f.size, "expected some voiced frames"
    return float(np.median(f))


@pytest.mark.parametrize("hz", [110.0, 220.0, 440.0])
def test_pyin_pure_tone_within_a_few_cents(hz):
    t = np.arange(int(2.0 * SR)) / SR
    y = (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    frames = extract_f0(y, sr=SR)
    est = _voiced_median_hz(frames)
    cents = abs(hz_to_midi(est) - hz_to_midi(hz)) * 100
    assert cents < 25, f"{est:.2f} Hz off target {hz} by {cents:.1f} cents"


def test_pyin_silence_is_unvoiced():
    y = np.zeros(int(1.0 * SR), dtype=np.float32)
    frames = extract_f0(y, sr=SR)
    voiced = np.isfinite(frames.f0_hz) & (frames.conf >= 0.5)
    assert voiced.mean() < 0.1


def test_pyin_glissando_is_monotonic():
    # Sweep one octave 220 -> 440 Hz; median f0 of first half < second half.
    n = int(2.0 * SR)
    t = np.arange(n) / SR
    inst = np.linspace(220.0, 440.0, n)
    phase = 2 * np.pi * np.cumsum(inst) / SR
    y = (0.5 * np.sin(phase)).astype(np.float32)
    frames = extract_f0(y, sr=SR)
    mid = len(frames) // 2
    first = frames.f0_hz[:mid]
    second = frames.f0_hz[mid:]
    f1 = np.nanmedian(first[np.isfinite(first)])
    f2 = np.nanmedian(second[np.isfinite(second)])
    assert f1 < f2


def test_frames_aligned_and_typed():
    y = synth_melody([(69, 1.0)])
    frames = extract_f0(y, sr=SR)
    assert len(frames) == frames.times.shape[0] == frames.f0_hz.shape[0] == frames.conf.shape[0]
    assert frames.sample_rate == SR
    est = _voiced_median_hz(frames)
    assert abs(est - midi_to_hz(69)) < 10


def test_extract_array_requires_sr():
    with pytest.raises(ValueError):
        extract_f0(np.zeros(1000, dtype=np.float32))


def test_unknown_engine_raises():
    with pytest.raises(ValueError):
        extract_f0(np.zeros(1000, dtype=np.float32), sr=SR, engine="bogus")
