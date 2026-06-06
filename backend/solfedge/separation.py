"""Vocal/instrumental separation via Demucs (``htdemucs``).

Host-agnostic: device comes from the ``device`` argument or the
``SOLFEDGE_DEVICE`` env var (default ``"cpu"``), so a GPU is a drop-in later
without code changes. This is heavy and slow on CPU — in the full system it runs
asynchronously in a worker, never in a request.

NOTE (this container): the Demucs model-weight CDNs (dl.fbaipublicfiles.com,
download.pytorch.org, huggingface.co) are blocked by network policy, so a real
run raises :class:`SeparationUnavailable` here. Use the pipeline's
``--skip-separation`` to feed a vocal/clean WAV directly. The wrapper runs for
real in any environment whose network permits the weights.
"""

from __future__ import annotations

import os
from pathlib import Path


class SeparationUnavailable(RuntimeError):
    """Raised when Demucs cannot run (missing dependency or unreachable weights)."""


def resolve_device(device: str | None = None) -> str:
    """Pick the compute device: explicit arg → ``SOLFEDGE_DEVICE`` → ``"cpu"``."""
    return device or os.environ.get("SOLFEDGE_DEVICE", "cpu")


def separate(input_path: str, out_dir: str, device: str | None = None) -> dict[str, str]:
    """Split ``input_path`` into vocals and instrumental stems.

    Args:
        input_path: source audio (mp3/wav).
        out_dir: directory to write ``vocals.wav`` and ``instrumental.wav``.
        device: ``"cuda"`` or ``"cpu"``; defaults via :func:`resolve_device`.

    Returns:
        ``{"vocals_path": ..., "instrumental_path": ...}``.

    Raises:
        SeparationUnavailable: Demucs/torch missing, or weights unreachable.
    """
    device = resolve_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import torch  # noqa: F401
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise SeparationUnavailable(
            "Demucs not installed. Install the extra: pip install 'solfedge[separation]'"
        ) from exc

    try:
        model = get_model("htdemucs")
    except Exception as exc:  # weight download / network failures surface here
        raise SeparationUnavailable(
            "Could not load htdemucs weights. In this container the model CDNs "
            "(dl.fbaipublicfiles.com / download.pytorch.org / huggingface.co) are "
            "blocked; run where the network permits, or use --skip-separation."
        ) from exc

    model.to(device)
    model.eval()

    wav = AudioFile(input_path).read(
        samplerate=model.samplerate, channels=model.audio_channels
    )
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)

    sources = apply_model(model, wav[None], device=device, progress=True)[0]
    sources = sources * ref.std() + ref.mean()

    stem_index = {name: i for i, name in enumerate(model.sources)}
    vocals = sources[stem_index["vocals"]]
    instrumental = sum(
        sources[i] for name, i in stem_index.items() if name != "vocals"
    )

    vocals_path = out / "vocals.wav"
    instrumental_path = out / "instrumental.wav"
    save_audio(vocals, str(vocals_path), model.samplerate)
    save_audio(instrumental, str(instrumental_path), model.samplerate)

    return {
        "vocals_path": str(vocals_path),
        "instrumental_path": str(instrumental_path),
    }
