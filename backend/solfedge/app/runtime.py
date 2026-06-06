"""Process-wide singletons (storage + job queue), built from settings.

Kept separate from ``main.py`` so the background worker thread can reach the
same storage/queue without importing the FastAPI app. Cached; tests call
:func:`reset_caches` after pointing env at temp dirs.
"""

from __future__ import annotations

from functools import lru_cache

from .config import get_settings
from .jobs import InlineJobQueue, JobQueue, ThreadJobQueue
from .storage import LocalFileStore, Storage


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    return LocalFileStore(get_settings().files_dir)


@lru_cache(maxsize=1)
def get_queue() -> JobQueue:
    if get_settings().inline_jobs:
        return InlineJobQueue()
    return ThreadJobQueue(max_workers=1)


def reset_caches() -> None:
    get_storage.cache_clear()
    get_queue.cache_clear()
