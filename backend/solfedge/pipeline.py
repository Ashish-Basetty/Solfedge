"""Offline pipeline CLI: audio file → ``notes.json`` (+ optional plot).

    audio -> [separate vocals] -> extract f0 -> segment into notes -> notes.json

Run::

    python -m solfedge.pipeline INPUT [--skip-separation] [--engine pyin|crepe]
                                      [--out DIR] [--plot]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .notes import segment_notes
from .pitch_offline import Frames, extract_f0
from .separation import SeparationUnavailable, separate


def build_notes_json(frames: Frames, **segment_kwargs) -> dict:
    """Assemble the ``notes.json`` payload from a :class:`Frames` contour.

    Schema (matches the full plan's Stage 3 contract)::

        { sample_rate, hop, frames:[{t,f0_hz,conf}], notes:[{start,end,midi,freq_hz,conf}] }
    """
    notes = segment_notes(frames.times, frames.f0_hz, frames.conf, **segment_kwargs)
    return {
        "sample_rate": int(frames.sample_rate),
        "hop": int(frames.hop),
        "frames": [
            {"t": _round(t), "f0_hz": _nan_to_none(f), "conf": _round(c)}
            for t, f, c in zip(frames.times, frames.f0_hz, frames.conf)
        ],
        "notes": [
            {
                "start": _round(n.start),
                "end": _round(n.end),
                "midi": n.midi,
                "freq_hz": _round(n.freq_hz),
                "conf": _round(n.conf),
            }
            for n in notes
        ],
    }


def run(
    input_path: str,
    out_dir: str,
    *,
    skip_separation: bool = False,
    engine: str = "pyin",
    plot: bool = False,
) -> dict:
    """Execute the pipeline and write ``notes.json`` (and ``plot.png`` if asked).

    Returns the notes.json payload dict.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if skip_separation:
        vocals_path = input_path
    else:
        stems = separate(input_path, str(out))  # may raise SeparationUnavailable
        vocals_path = stems["vocals_path"]

    frames = extract_f0(vocals_path, engine=engine)
    payload = build_notes_json(frames)

    notes_path = out / "notes.json"
    notes_path.write_text(json.dumps(payload, indent=2))

    if plot:
        _write_plot(frames, payload["notes"], out / "plot.png")

    return payload


def _round(x: float, ndigits: int = 4) -> float:
    return round(float(x), ndigits)


def _nan_to_none(x: float):
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def _write_plot(frames: Frames, notes: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .notes import midi_to_hz

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames.times, frames.f0_hz, ".", ms=2, color="0.6", label="f0 (frames)")
    for n in notes:
        ax.plot(
            [n["start"], n["end"]],
            [midi_to_hz(n["midi"])] * 2,
            "-",
            lw=3,
            color="tab:red",
        )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("Extracted f0 (grey) and segmented target notes (red)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="solfedge-extract", description=__doc__)
    parser.add_argument("input", help="input audio file (wav/mp3)")
    parser.add_argument("--out", default="out", help="output directory (default: out)")
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="treat input as the vocal stem; skip Demucs (use when weights are unreachable)",
    )
    parser.add_argument("--engine", choices=["pyin", "crepe"], default="pyin")
    parser.add_argument("--plot", action="store_true", help="also write plot.png")
    args = parser.parse_args(argv)

    try:
        payload = run(
            args.input,
            args.out,
            skip_separation=args.skip_separation,
            engine=args.engine,
            plot=args.plot,
        )
    except SeparationUnavailable as exc:
        parser.exit(2, f"separation unavailable: {exc}\n(hint: retry with --skip-separation)\n")

    print(f"wrote {len(payload['notes'])} notes to {Path(args.out) / 'notes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
