"""Equal-temperament note math + f0 → note segmentation.

This module is the single, documented source of truth for the
frequency↔MIDI↔name conversions (A4 = 440 Hz, MIDI 69). The TypeScript
frontend mirrors the same formulas — see ``shared/NOTES_MATH.md``. Keep the
two in sync and covered by tests on both sides.

Everything here is pure (no audio I/O), so it is deterministically testable
with synthetic inputs and reusable by the future scoring engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

# Tuning reference: MIDI note 69 ("A4") == 440 Hz.
A4_HZ = 440.0
A4_MIDI = 69

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(hz: float) -> float:
    """Frequency (Hz) → fractional MIDI number. ``hz_to_midi(440) == 69``."""
    return A4_MIDI + 12.0 * np.log2(np.asarray(hz, dtype=float) / A4_HZ)


def midi_to_hz(midi: float) -> float:
    """MIDI number → frequency (Hz). ``midi_to_hz(69) == 440``."""
    return A4_HZ * 2.0 ** ((np.asarray(midi, dtype=float) - A4_MIDI) / 12.0)


def midi_to_name(midi: int) -> str:
    """Integer MIDI number → scientific pitch name, e.g. ``69 -> "A4"``."""
    midi = int(round(midi))
    name = _NOTE_NAMES[midi % 12]
    octave = midi // 12 - 1  # MIDI 12 == C0, so MIDI 60 == C4.
    return f"{name}{octave}"


def cents_off(hz: float, target_midi: float) -> float:
    """Signed cents deviation of ``hz`` from the pitch ``target_midi``.

    Defined here (not only in the future scoring engine) so live scoring and
    offline segmentation share one definition. 100 cents == one semitone.
    """
    return float((hz_to_midi(hz) - target_midi) * 100.0)


@dataclass
class Note:
    """A discrete sung/target note on the timeline."""

    start: float  # seconds
    end: float  # seconds
    midi: int
    freq_hz: float
    conf: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


def segment_notes(
    times: Sequence[float],
    f0_hz: Sequence[float],
    conf: Sequence[float],
    *,
    conf_thresh: float = 0.5,
    min_dur_s: float = 0.08,
    smooth_median: int = 5,
    merge_semitone_tol: float = 0.6,
) -> list[Note]:
    """Turn a per-frame f0 contour into discrete notes.

    Pipeline: voiced-gate by confidence → median-smooth the (voiced) f0 in the
    MIDI domain → quantize to the nearest semitone → merge contiguous same-MIDI
    frames into notes, dropping any shorter than ``min_dur_s`` (suppresses
    vibrato/transient over-segmentation).

    Args:
        times: frame centre times in seconds (monotonic, length N).
        f0_hz: estimated fundamental per frame; NaN/<=0 means unvoiced.
        conf: per-frame confidence/voiced-probability in [0, 1].
        conf_thresh: frames with ``conf < conf_thresh`` are treated as unvoiced.
        min_dur_s: minimum note duration to keep.
        smooth_median: median-filter window (frames) applied to MIDI pitch;
            <=1 disables smoothing. Even values are bumped to the next odd.
        merge_semitone_tol: kept for API symmetry with the frontend; semitone
            quantization already enforces this tolerance.

    Returns:
        Notes ordered by start time.
    """
    t = np.asarray(times, dtype=float)
    f = np.asarray(f0_hz, dtype=float)
    c = np.asarray(conf, dtype=float)
    n = t.shape[0]
    if not (f.shape[0] == c.shape[0] == n):
        raise ValueError("times, f0_hz and conf must have equal length")
    if n == 0:
        return []

    voiced = np.isfinite(f) & (f > 0) & (c >= conf_thresh)

    # Fractional MIDI per frame; NaN where unvoiced.
    midi = np.full(n, np.nan)
    midi[voiced] = hz_to_midi(f[voiced])

    if smooth_median and smooth_median > 1:
        midi = _median_smooth_voiced(midi, smooth_median)

    # Quantize voiced frames to the nearest semitone; -1 marks unvoiced/rest.
    quant = np.where(np.isfinite(midi), np.round(midi), np.nan)

    # Estimate frame hop for end-time of the final frame in a run.
    hop = float(np.median(np.diff(t))) if n > 1 else 0.0

    notes: list[Note] = []
    run_start_idx: int | None = None
    run_midi: int | None = None

    def _flush(end_idx: int) -> None:
        nonlocal run_start_idx, run_midi
        if run_start_idx is None or run_midi is None:
            return
        start = float(t[run_start_idx])
        end = float(t[end_idx]) + hop
        if end - start >= min_dur_s:
            idx = slice(run_start_idx, end_idx + 1)
            freqs = f[idx][np.isfinite(f[idx]) & (f[idx] > 0)]
            confs = c[idx][np.isfinite(c[idx])]
            freq_hz = float(np.median(freqs)) if freqs.size else float(midi_to_hz(run_midi))
            note_conf = float(np.mean(confs)) if confs.size else 0.0
            notes.append(
                Note(start=start, end=end, midi=int(run_midi), freq_hz=freq_hz, conf=note_conf)
            )
        run_start_idx = None
        run_midi = None

    for i in range(n):
        q = quant[i]
        if not np.isfinite(q):
            _flush(i - 1)
            continue
        qi = int(q)
        if run_midi is None:
            run_start_idx, run_midi = i, qi
        elif qi != run_midi:
            _flush(i - 1)
            run_start_idx, run_midi = i, qi
    _flush(n - 1)

    return notes


def _median_smooth_voiced(values: np.ndarray, window: int) -> np.ndarray:
    """Centered median filter that ignores NaN (unvoiced) neighbours.

    A plain median filter would let NaNs swallow voiced frames; here unvoiced
    frames stay NaN and voiced frames are smoothed using only voiced neighbours.
    """
    if window % 2 == 0:
        window += 1
    half = window // 2
    out = values.copy()
    n = values.shape[0]
    for i in range(n):
        if not np.isfinite(values[i]):
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = values[lo:hi]
        win = win[np.isfinite(win)]
        if win.size:
            out[i] = np.median(win)
    return out
