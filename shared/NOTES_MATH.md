# Note math — the cross-language contract

These formulas are the **single source of truth** for pitch math. The Python
implementation lives in `backend/solfedge/notes.py`; the TypeScript frontend
(future PR) must mirror this exactly so the offline target and the live overlay
agree on what a note is. Cover both sides with the same test cases.

## Constants
- Tuning reference: **A4 = 440 Hz = MIDI 69**.
- Equal temperament: 12 equal semitones per octave; 100 cents per semitone.

## Conversions

```
hz_to_midi(hz)   = 69 + 12 * log2(hz / 440)
midi_to_hz(midi) = 440 * 2 ** ((midi - 69) / 12)
cents_off(hz, target_midi) = (hz_to_midi(hz) - target_midi) * 100
```

## Note names
Scientific pitch notation, sharps only:

```
names  = [C, C#, D, D#, E, F, F#, G, G#, A, A#, B]
name   = names[midi % 12]
octave = floor(midi / 12) - 1        # MIDI 60 -> "C4", MIDI 69 -> "A4"
```

## Anchor test cases (must hold in py and ts)
| input | function | output |
|---|---|---|
| 440 | `hz_to_midi` | 69 |
| 69 | `midi_to_hz` | 440 |
| 220 | `hz_to_midi` | 57 |
| 81 | `midi_to_hz` | 880 |
| 69 | `midi_to_name` | "A4" |
| 60 | `midi_to_name` | "C4" |
| (660≈midi 69.5 ref) | `cents_off(hz, 69)` for midi 69.5 | +50 |

> Note: the **live** mic pitch detector (browser YIN in an AudioWorklet) is a
> separate implementation from the offline extractor (pYIN/CREPE) — only this
> note math is shared between them.
