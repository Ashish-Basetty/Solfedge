"""Solfedge offline audio pipeline (M0).

Turns an audio file into a target melody (`notes.json`):
    audio -> [separate vocals] -> extract f0 -> segment into notes.

The equal-temperament note math in :mod:`solfedge.notes` is the cross-language
source of truth; the TS frontend mirrors it (see ``shared/NOTES_MATH.md``).
"""

__all__ = ["notes", "pitch_offline", "separation", "pipeline"]
