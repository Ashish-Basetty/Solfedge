"""Tests for the shared note math and f0 → note segmentation (pure functions)."""

import numpy as np
import pytest

from solfedge.notes import (
    Note,
    cents_off,
    hz_to_midi,
    midi_to_hz,
    midi_to_name,
    segment_notes,
)


def test_a4_anchor():
    assert hz_to_midi(440.0) == pytest.approx(69.0)
    assert midi_to_hz(69) == pytest.approx(440.0)


def test_hz_midi_round_trip():
    for midi in [21, 48, 60, 69, 81, 108]:
        assert hz_to_midi(midi_to_hz(midi)) == pytest.approx(midi, abs=1e-9)


def test_octave_relationship():
    # One octave up doubles the frequency and adds 12 to the MIDI number.
    assert midi_to_hz(81) == pytest.approx(880.0)
    assert hz_to_midi(220.0) == pytest.approx(57.0)


@pytest.mark.parametrize(
    "midi,name",
    [(69, "A4"), (60, "C4"), (61, "C#4"), (12, "C0"), (108, "C8"), (21, "A0")],
)
def test_midi_to_name(midi, name):
    assert midi_to_name(midi) == name


def test_cents_off():
    assert cents_off(440.0, 69) == pytest.approx(0.0, abs=1e-9)
    # A quarter-tone sharp of A4 is +50 cents.
    quarter_sharp = midi_to_hz(69.5)
    assert cents_off(quarter_sharp, 69) == pytest.approx(50.0, abs=1e-6)


def _contour(midis_durations, hop=0.01, sr_conf=1.0):
    """Build (times, f0, conf) for a sequence of (midi, duration_s) segments."""
    times, f0, conf = [], [], []
    t = 0.0
    for midi, dur in midis_durations:
        nframes = int(round(dur / hop))
        for _ in range(nframes):
            times.append(t)
            f0.append(float(midi_to_hz(midi)) if midi is not None else np.nan)
            conf.append(sr_conf if midi is not None else 0.0)
            t += hop
    return np.array(times), np.array(f0), np.array(conf)


def test_segment_three_notes():
    times, f0, conf = _contour([(60, 0.4), (64, 0.4), (67, 0.4)])
    notes = segment_notes(times, f0, conf)
    assert [n.midi for n in notes] == [60, 64, 67]
    # Ordered, non-overlapping, roughly the right durations.
    assert all(notes[i].start < notes[i + 1].start for i in range(len(notes) - 1))
    for n in notes:
        assert n.duration == pytest.approx(0.4, abs=0.03)


def test_segment_drops_rests_and_short_notes():
    # A long C4, a short blip (should be dropped), then a long G4.
    times, f0, conf = _contour([(60, 0.4), (None, 0.2), (72, 0.03), (None, 0.1), (67, 0.4)])
    notes = segment_notes(times, f0, conf, min_dur_s=0.08)
    assert [n.midi for n in notes] == [60, 67]


def test_segment_silence_yields_no_notes():
    times, f0, conf = _contour([(None, 0.5)])
    assert segment_notes(times, f0, conf) == []


def test_segment_low_confidence_gated():
    times, f0, conf = _contour([(60, 0.4)])
    conf[:] = 0.2  # below default threshold
    assert segment_notes(times, f0, conf, conf_thresh=0.5) == []


def test_segment_vibrato_not_oversplit():
    # ±30 cents wobble around A4 should stay a single A4 note.
    hop = 0.01
    n = 50
    times = np.arange(n) * hop
    cents = 30.0 * np.sin(np.linspace(0, 6 * np.pi, n))
    f0 = midi_to_hz(69 + cents / 100.0)
    conf = np.ones(n)
    notes = segment_notes(times, f0, conf)
    assert [nt.midi for nt in notes] == [69]


def test_segment_length_mismatch_raises():
    with pytest.raises(ValueError):
        segment_notes([0.0, 0.1], [440.0], [1.0])


def test_note_to_dict():
    note = Note(start=0.0, end=0.5, midi=69, freq_hz=440.0, conf=0.9)
    assert note.to_dict() == {
        "start": 0.0,
        "end": 0.5,
        "midi": 69,
        "freq_hz": 440.0,
        "conf": 0.9,
    }
