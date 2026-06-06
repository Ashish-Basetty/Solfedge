"""Background job queue.

Demucs separation is far too heavy/long for a request thread, so processing is
enqueued and run out-of-band. The MVP uses an in-process thread pool (no Redis
to install/run locally); ``JobQueue`` is the seam where RQ/Celery slots in for
production.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

log = logging.getLogger(__name__)


class JobQueue(ABC):
    @abstractmethod
    def enqueue(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        ...


class InlineJobQueue(JobQueue):
    """Run jobs synchronously in the calling thread. Used by tests."""

    def enqueue(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        func(*args, **kwargs)


class ThreadJobQueue(JobQueue):
    """Run jobs on a background thread pool (serial by default).

    Single worker keeps memory bounded — Demucs is RAM-hungry and we don't want
    two separations at once on a laptop. Exceptions are logged, never raised
    into the executor (the job itself records FAILED status in the DB).
    """

    def __init__(self, max_workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="solfedge-job")

    def enqueue(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        future = self._pool.submit(func, *args, **kwargs)
        future.add_done_callback(self._log_exc)

    @staticmethod
    def _log_exc(future) -> None:
        exc = future.exception()
        if exc is not None:  # pragma: no cover - defensive logging
            log.exception("background job failed", exc_info=exc)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
