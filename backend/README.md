# Solfedge backend

Two layers:

1. **Offline pipeline (M0, library)** — `solfedge.*`: turns an audio file into a
   target melody.
   ```
   audio -> [separate vocals (Demucs)] -> extract f0 (pYIN) -> segment -> notes.json (+ plot)
   ```
2. **Web service (`solfedge.app`)** — FastAPI app + async job pipeline: upload an
   MP3, process it in the background, poll for status, fetch stems + notes.

## Install & test
```bash
cd backend
pip install -e '.[dev]'
pytest                       # 42 tests, deterministic on synthetic signals
```

## Run the web service
```bash
pip install -e '.[app]'
# No Demucs weights handy? run the whole flow in degraded mode (upload IS the
# vocal stem; no real separation):
SOLFEDGE_SKIP_SEPARATION=1 uvicorn solfedge.app.main:app --reload
```

Endpoints:
| Method | Path | Purpose |
|---|---|---|
| `POST` | `/songs` (multipart `file`, optional `title`) | upload → `PENDING`, enqueue processing |
| `GET`  | `/songs` | library list (newest first) |
| `GET`  | `/songs/{id}` | status + stem URLs + `notes.json` (when `READY`) |
| `GET`  | `/files/{key}` | static serving of stored stems / notes |

Try it:
```bash
curl -F "file=@song.mp3" -F "title=My Song" localhost:8000/songs   # -> {id, status: PENDING}
curl localhost:8000/songs/<id>                                     # poll until status == READY
```

Status flow: `PENDING → PROCESSING → READY` (or `FAILED`, with `error` set).

### Service layout & config
| File | Purpose |
|---|---|
| `solfedge/app/config.py` | env-driven `Settings` (data dir, db url, device, flags) |
| `solfedge/app/storage.py` | `Storage` iface + `LocalFileStore` (S3/MinIO later) |
| `solfedge/app/db.py`, `models.py` | SQLAlchemy engine/session + `Song` model |
| `solfedge/app/jobs.py` | `JobQueue` iface + threaded (prod) / inline (test) queues |
| `solfedge/app/processing.py` | the job: separate → extract → store → set status |
| `solfedge/app/routes/songs.py` | upload / list / detail endpoints |

Env vars: `SOLFEDGE_DATA_DIR` (default `./data`), `SOLFEDGE_DATABASE_URL`
(default SQLite under the data dir), `SOLFEDGE_DEVICE` (`cpu`/`cuda`),
`SOLFEDGE_SKIP_SEPARATION`, `SOLFEDGE_INLINE_JOBS`.

## Run the pipeline
```bash
# On a vocal/clean WAV (skips separation):
python -m solfedge.pipeline INPUT.wav --skip-separation --plot --out out/
# -> out/notes.json (+ out/plot.png)

# Full pipeline incl. Demucs separation (requires the [separation] extra and
# network access to the model weights — see note below):
pip install -e .[separation]
python -m solfedge.pipeline INPUT.mp3 --out out/
```

CLI: `python -m solfedge.pipeline INPUT [--skip-separation] [--engine pyin|crepe] [--out DIR] [--plot]`

## Modules
| File | Purpose |
|---|---|
| `solfedge/notes.py` | Equal-temperament math (A4=440) + f0→note segmentation. Source of truth, mirrored in TS (`shared/NOTES_MATH.md`). |
| `solfedge/pitch_offline.py` | `extract_f0()` — pYIN (default, no downloads) / CREPE (optional). |
| `solfedge/separation.py` | `separate()` — Demucs `htdemucs` wrapper; device via `SOLFEDGE_DEVICE` (default `cpu`). |
| `solfedge/pipeline.py` | CLI glue → `notes.json` + plot. |

## notes.json schema
```json
{
  "sample_rate": 22050,
  "hop": 220,
  "frames": [{"t": 0.0, "f0_hz": 261.5, "conf": 0.93}],
  "notes":  [{"start": 0.0, "end": 0.47, "midi": 60, "freq_hz": 261.5, "conf": 0.93}]
}
```
`f0_hz` is `null` on unvoiced frames.

## Engine choice
- **pYIN** (default): pure DSP via `librosa.pyin`, no model download, harmonic-robust. Used for tests and the default run.
- **CREPE** (`--engine crepe`, optional `[crepe]` extra): higher accuracy on real vocals, pulls in TensorFlow, slow on CPU.

## Separation / network note
Demucs downloads `htdemucs` weights from `dl.fbaipublicfiles.com` (with
`download.pytorch.org` / `huggingface.co` as alternates). These CDNs are blocked
in the build sandbox, so `separate()` raises `SeparationUnavailable` there; use
`--skip-separation` with a vocal stem. The wrapper runs unchanged wherever the
network permits the weights. `SOLFEDGE_DEVICE=cuda` selects a GPU when available.
```
