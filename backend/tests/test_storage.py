"""LocalFileStore round-trip + safety."""

import pytest

from solfedge.app.storage import LocalFileStore


def test_put_get_roundtrip(tmp_path):
    store = LocalFileStore(tmp_path / "files")
    key = "abc123/original.mp3"
    assert not store.exists(key)
    store.put(key, b"hello")
    assert store.exists(key)
    assert store.get(key) == b"hello"


def test_path_for_creates_parent(tmp_path):
    store = LocalFileStore(tmp_path / "files")
    p = store.path_for("song/vocals.wav")
    assert p.parent.is_dir()


def test_url_uses_prefix(tmp_path):
    store = LocalFileStore(tmp_path / "files", url_prefix="/files")
    assert store.url("song/notes.json") == "/files/song/notes.json"


def test_rejects_path_traversal(tmp_path):
    store = LocalFileStore(tmp_path / "files")
    with pytest.raises(ValueError):
        store.put("../escape.txt", b"x")
