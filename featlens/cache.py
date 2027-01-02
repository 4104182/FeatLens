"""Opt-in on-disk cache for extracted features.

Extraction is the slow part; the rendered view (PCA / cosine / k-means / …) is cheap. So caching
the per-image ``[L, D, h, w]`` feature stack keyed on *what determines it* makes re-renders — and
especially the interactive demo, where the same image is re-colored on every click — instant.

The cache is **opt-in** (``cache=True``) so nothing writes to disk by surprise. The key includes
the image *content* (not its path) so editing an image invalidates its entry automatically.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch

DEFAULT_MAX_BYTES = 2 * 1024**3  # 2 GiB cap so the cache can't balloon after heavy use
_VALID_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def default_cache_dir() -> Path:
    """``FEATLENS_CACHE_DIR`` env var, else ``~/.cache/featlens``."""
    env = os.environ.get("FEATLENS_CACHE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "featlens"


def default_max_bytes() -> int:
    """``FEATLENS_CACHE_MAX_BYTES`` env var (bytes), else 2 GiB. ``<= 0`` means unlimited."""
    env = os.environ.get("FEATLENS_CACHE_MAX_BYTES")
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    return DEFAULT_MAX_BYTES


def make_key(
    image_bytes: bytes,
    model_id: str,
    img_size: int,
    resize_mode: str,
    layers: Sequence[int],
    pretrained: bool = True,
    dtype: str = "float32",
) -> str:
    """Stable sha1 over everything that determines the extracted feature stack."""
    h = hashlib.sha1()
    h.update(image_bytes)
    h.update(b"\x00")
    h.update(str(model_id).encode())
    h.update(f"|{int(img_size)}|{resize_mode}|{int(pretrained)}|".encode())
    h.update(",".join(str(int(x)) for x in sorted(layers)).encode())
    if dtype != "float32":  # float32 keys stay as before, so existing caches remain valid
        h.update(f"|{dtype}".encode())
    return h.hexdigest()


class FeatureCache:
    """Tiny content-addressed cache of feature tensors saved with ``torch.save``."""

    def __init__(self, cache_dir: str | None = None, max_bytes: int | None = None):
        self.dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = default_max_bytes() if max_bytes is None else int(max_bytes)

    def _path(self, key: str) -> Path:
        if not isinstance(key, str) or not _VALID_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid cache key: {key!r}")
        return self.dir / f"{key}.pt"

    def get(self, key: str) -> torch.Tensor | None:
        p = self._path(key)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(p, flags)
        except OSError:
            return None  # missing or symlink -> treat as a miss
        try:
            with os.fdopen(fd, "rb") as f:
                tensor = torch.load(f, map_location="cpu", weights_only=True)
                try:
                    target = f.fileno() if os.utime in os.supports_fd else p
                    os.utime(target, None)  # bump mtime for LRU eviction
                except OSError:
                    pass
        except Exception:
            return None  # corrupt / unsafe / partial write -> treat as a miss
        return tensor

    def put(self, key: str, tensor: torch.Tensor) -> None:
        path = self._path(key)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".pt.tmp", dir=self.dir)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                torch.save(tensor.detach().cpu(), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)  # atomic so readers never see a partial file
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._evict(keep=path)

    def _evict(self, keep: Path | None = None) -> None:
        """Drop least-recently-used entries until the cache is back under ``max_bytes``.

        ``keep`` is never evicted (the entry just written), so a fresh ``put`` can't delete
        itself when many entries share the same coarse mtime.
        """
        if self.max_bytes <= 0:
            return
        files = []
        for p in self.dir.glob("*.pt"):
            try:
                files.append((p, p.stat()))
            except OSError:
                continue
        total = sum(st.st_size for _, st in files)
        if total <= self.max_bytes:
            return
        for p, st in sorted(files, key=lambda x: x[1].st_mtime):  # oldest first
            if p == keep:
                continue
            try:
                p.unlink()
            except OSError:
                continue
            total -= st.st_size
            if total <= self.max_bytes:
                break
