"""Object/file storage abstraction.

The rest of the app speaks only to the :class:`Storage` interface, so the local
filesystem store used in the MVP can be swapped for S3/MinIO later without
touching callers. Keys are POSIX-style relative paths, namespaced per song,
e.g. ``"<song_id>/original.mp3"``, ``"<song_id>/vocals.wav"``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Storage(ABC):
    """Minimal blob store: write bytes, read them back, expose a serve URL."""

    @abstractmethod
    def put(self, key: str, data: bytes) -> str:
        """Write ``data`` under ``key``; return the key."""

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Read the bytes stored under ``key``."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        ...

    @abstractmethod
    def path_for(self, key: str) -> Path:
        """Local filesystem path the worker can read/write directly.

        The audio library (Demucs, librosa) operates on file paths, so the
        worker needs a real path. For a local store this is the backing file;
        an S3 store would stage to a temp file and return that.
        """

    @abstractmethod
    def url(self, key: str) -> str:
        """Browser-reachable URL for the stored object."""


class LocalFileStore(Storage):
    """Filesystem-backed store rooted at ``root``, served under ``url_prefix``."""

    def __init__(self, root: Path, url_prefix: str = "/files") -> None:
        self.root = Path(root)
        self.url_prefix = url_prefix.rstrip("/")
        self.root.mkdir(parents=True, exist_ok=True)

    def _abs(self, key: str) -> Path:
        # Guard against path traversal escaping the store root.
        p = (self.root / key).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError(f"key escapes store root: {key!r}")
        return p

    def put(self, key: str, data: bytes) -> str:
        p = self._abs(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        return self._abs(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._abs(key).exists()

    def path_for(self, key: str) -> Path:
        p = self._abs(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def url(self, key: str) -> str:
        return f"{self.url_prefix}/{key}"
