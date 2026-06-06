"""Runtime configuration, sourced from environment variables.

All knobs are env-driven so the same code runs locally (SQLite + local file
store) and, later, in the cloud (Postgres + object store) with no edits.

Env vars:
    SOLFEDGE_DATA_DIR     base dir for the local file store + SQLite db (default ./data)
    SOLFEDGE_DATABASE_URL SQLAlchemy URL (default sqlite:///<data>/solfedge.db)
    SOLFEDGE_DEVICE       Demucs device, "cpu"/"cuda" (consumed in solfedge.separation)
    SOLFEDGE_SKIP_SEPARATION  "1" to skip Demucs and treat the upload as the vocal
                              stem — lets the full flow run locally without the
                              (often network-gated) htdemucs weights.
    SOLFEDGE_INLINE_JOBS  "1" to run processing jobs synchronously in-process
                          (used by tests; production uses the threaded queue).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_url: str
    skip_separation: bool
    inline_jobs: bool

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once. Tests reset via ``get_settings.cache_clear()``."""
    data_dir = Path(os.environ.get("SOLFEDGE_DATA_DIR", "./data")).resolve()
    database_url = os.environ.get(
        "SOLFEDGE_DATABASE_URL", f"sqlite:///{data_dir / 'solfedge.db'}"
    )
    return Settings(
        data_dir=data_dir,
        database_url=database_url,
        skip_separation=_flag("SOLFEDGE_SKIP_SEPARATION"),
        inline_jobs=_flag("SOLFEDGE_INLINE_JOBS"),
    )
