# Solfedge — Roadmap

Solfedge is a game-like vocal-training platform: upload an MP3 → isolate the
vocals → extract the target melody → render a scrolling piano roll → sing along
while scoring pitch against the target in near-real-time. The dominant design
driver is **live-feedback latency**: the live mic path must feel instantaneous;
the upload/separation path may be slow and asynchronous.

## Decisions locked in
- **Stack:** React + TypeScript frontend, Python FastAPI backend + Python worker.
- **Live pitch detection:** in-browser (Web Audio `AudioWorklet`, YIN/autocorrelation).
- **v1 scope:** single-user local MVP. Defer real auth + cloud object store; use a
  local file store (or MinIO) + Postgres/SQLite, one implicit user. Build the audio
  pipeline + game loop first; keep clean seams for multi-user later.
- **Separation:** Demucs (`htdemucs`), async on upload, host-agnostic (GPU/CPU via config).

## Two *separate* pitch-detection contexts
| Context | When | Latency | Accuracy | Engine |
|---|---|---|---|---|
| **Target extraction** | offline, once/song at upload | none | maximum | pYIN (default) / CREPE |
| **Live mic** | real-time while singing | critical (<~50 ms) | good enough | YIN in-browser |

They never share an implementation. Only the note math (`shared/NOTES_MATH.md`)
is shared. Why YIN over FFT peak-picking for the live path: FFT needs a large
window for sub-semitone resolution at low pitches (= more buffered audio = more
latency) and suffers octave/harmonic errors; YIN/autocorrelation gets sub-Hz
accuracy from ~2 periods of the lowest note and is harmonic-robust.

## Architecture
```
 Browser (React+TS)                  Backend (FastAPI)          Worker (Python)
 Upload  ── POST /songs (mp3) ──────▶ Song(status=PENDING)
                                       enqueue job ────────────▶ 1. Demucs separate
 Library ◀─ GET /songs (poll) ─────── PENDING/READY/FAILED       2. pYIN/CREPE extract
 Practice ◀ GET /songs/{id} ───────── stems + notes ◀─────────── 3. write stems + notes.json
   ├─ play instrumental (Web Audio)                              update Song(status=READY)
   ├─ scroll piano roll (canvas)
   ├─ mic → AudioWorklet (YIN) → live pitch
   └─ scoring engine → overlay + stats ── POST /sessions ──────▶ persist score
```
- **Storage:** object/file store for `original.mp3`, `vocals.wav`, `instrumental.wav`,
  `notes.json`; Postgres (or SQLite local) for metadata.
- **Queue:** Redis + RQ/Celery (not FastAPI `BackgroundTasks` — Demucs is too heavy).

## Stages
1. **Upload & storage** — `POST/GET /songs`, storage abstraction (local FS → S3/MinIO), `Song` model, enqueue job.
2. **Async separation** — `separate(input) -> {vocals, instrumental}` (Demucs `htdemucs`, host-agnostic); worker job + status.
3. **Offline target extraction** ✅ *(M0, done)* — `extract_f0` → `segment_notes` → `notes.json`.
4. **Library UI & status** — list songs with ready/processing/failed; poll until ready.
5. **Piano-roll & playback** — scrolling canvas of target notes synced to instrumental; playback clock is the single source of truth.
6. **Live mic pitch** — `AudioWorkletProcessor` + `yin()` → `{t, f0_hz, conf}`, timestamped to the playback clock.
7. **Scoring** — `scoreFrame(targetMidi, sungHz) -> {centsOff, inTune}`; session accuracy + per-note breakdown.
8. **Stats & progression** — persist sessions, history, basic gamification.

## Cross-cutting
- **Clock unification:** roll, live pitch, and scoring all reference `audio.currentTime`, never wall-clock.
- **Mic ↔ speaker bleed:** default headphones; enable `echoCancellation`; gate during target rests.
- **Demucs cost:** minutes on CPU → async + status polling; keep `separate()` host-agnostic for GPU later.
- **Monophonic limitation:** harmonized/backing vocals can't be perfectly tracked by a mono tracker (accepted for v1).
- **Note math drift:** one formula, mirrored py↔ts (`shared/NOTES_MATH.md`), tested on both sides.

## Milestones
- **M0 — Offline spike** ✅ `audio → extract → notes.json + plot`, shared note math. *(this PR, `backend/`)*
- **M1 — Static practice page:** load a pre-processed song, render piano roll, play instrumental in sync.
- **M2 — Live mic:** AudioWorklet + YIN, overlay live pitch.
- **M3 — Scoring:** compare sung vs target, end-of-session score.
- **M4 — Upload pipeline:** upload → async separate+extract → library status → practice.
- **M5 — Stats/game layer:** persistence, history, progression + polish.

## M0 status & environment note
The offline pipeline (Stage 3) is implemented and tested in `backend/`. The
Demucs separation wrapper (Stage 2) exists with the correct interface but its
model-weight CDNs (`dl.fbaipublicfiles.com`, `download.pytorch.org`,
`huggingface.co`) are blocked in the build sandbox, so separation is exercised
via `--skip-separation` (feed a vocal/clean WAV) and unit-tested by interface;
it runs for real wherever the network permits the weights. See `backend/README.md`.
