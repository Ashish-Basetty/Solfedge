"""Offline (batch) fundamental-frequency extraction.

Accuracy-first, latency-irrelevant: this runs once per song in the worker, never
in the live path. The live mic uses a separate, latency-bounded YIN in the
browser (see the full plan); the two never share an implementation.

Default engine is **pYIN** via :func:`librosa.pyin` — pure DSP, no model
download, robust against octave errors. CREPE is available as an optional,
higher-accuracy engine (``engine="crepe"``) but pulls in TensorFlow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

import numpy as np

AudioLike = Union[str, np.ndarray]


@dataclass
class Frames:
    """Per-frame f0 contour.

    Attributes:
        sample_rate: audio sample rate (Hz).
        hop: hop length between frames (samples).
        times: frame centre times (seconds), shape (N,).
        f0_hz: estimated fundamental per frame (Hz); NaN where unvoiced.
        conf: confidence / voiced-probability per frame in [0, 1].
    """

    sample_rate: int
    hop: int
    times: np.ndarray
    f0_hz: np.ndarray
    conf: np.ndarray = field(repr=False)

    def __len__(self) -> int:
        return int(self.times.shape[0])


def extract_f0(
    audio: AudioLike,
    sr: int | None = None,
    *,
    hop_s: float = 0.01,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    engine: str = "pyin",
) -> Frames:
    """Estimate the fundamental frequency over time.

    Args:
        audio: path to an audio file, or a 1-D float waveform. When passing an
            array, ``sr`` is required.
        sr: sample rate when ``audio`` is an array; if ``audio`` is a path this
            overrides the native rate (resampling), else the native rate is used.
        hop_s: hop between analysis frames in seconds (~10 ms default).
        fmin, fmax: search range for the fundamental (covers the vocal range).
        engine: ``"pyin"`` (default, librosa) or ``"crepe"`` (optional extra).

    Returns:
        A :class:`Frames` with aligned ``times``, ``f0_hz`` and ``conf``.
    """
    y, sr = _load_audio(audio, sr)
    hop = max(1, int(round(hop_s * sr)))

    if engine == "pyin":
        return _extract_pyin(y, sr, hop, fmin, fmax)
    if engine == "crepe":
        return _extract_crepe(y, sr, hop_s)
    raise ValueError(f"unknown engine {engine!r}; expected 'pyin' or 'crepe'")


def _load_audio(audio: AudioLike, sr: int | None) -> tuple[np.ndarray, int]:
    if isinstance(audio, np.ndarray):
        if sr is None:
            raise ValueError("sr is required when passing a waveform array")
        y = audio.astype(np.float32, copy=False)
        if y.ndim > 1:  # downmix to mono
            y = y.mean(axis=0)
        return y, int(sr)

    import librosa  # imported lazily so note math stays dependency-light

    y, native_sr = librosa.load(audio, sr=sr, mono=True)
    return y.astype(np.float32, copy=False), int(native_sr)


def _extract_pyin(y: np.ndarray, sr: int, hop: int, fmin: float, fmax: float) -> Frames:
    import librosa

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    # librosa marks unvoiced frames as NaN; keep that convention. Confidence is
    # the voiced probability, zeroed where unvoiced so gating is unambiguous.
    conf = np.where(np.isfinite(f0), voiced_prob, 0.0)
    return Frames(sample_rate=sr, hop=hop, times=times, f0_hz=f0, conf=conf)


def _extract_crepe(y: np.ndarray, sr: int, hop_s: float) -> Frames:
    try:
        import crepe  # noqa: F401
    except ImportError as exc:  # pragma: no cover - optional path
        raise RuntimeError(
            "engine='crepe' requires the 'crepe' extra: pip install 'solfedge[crepe]'"
        ) from exc
    import crepe

    step_ms = max(1, int(round(hop_s * 1000)))
    times, frequency, confidence, _ = crepe.predict(
        y, sr, step_size=step_ms, viterbi=True, verbose=0
    )
    hop = max(1, int(round(hop_s * sr)))
    # CREPE always emits a frequency; treat low-confidence frames as unvoiced.
    f0 = np.where(confidence >= 0.5, frequency, np.nan)
    return Frames(
        sample_rate=sr,
        hop=hop,
        times=np.asarray(times, dtype=float),
        f0_hz=f0,
        conf=np.asarray(confidence, dtype=float),
    )
