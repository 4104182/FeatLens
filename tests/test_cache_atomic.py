"""Regression tests for FeatureCache.put atomic temp-file handling and cleanup."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeTensor:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self


def _load_cache_module():
    if "torch" in sys.modules:
        return importlib.import_module("featlens.cache")
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.save = lambda obj, target: None
    fake_torch.load = lambda *args, **kwargs: None
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        return importlib.import_module("featlens.cache")


class TestFeatureCacheAtomicPut(unittest.TestCase):
    def test_put_does_not_overwrite_symlink_at_deterministic_tmp_path(self) -> None:
        cache_mod = _load_cache_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim.txt"
            victim.write_bytes(b"KEEP")
            cache_dir = root / "cache"
            cache_dir.mkdir()
            (cache_dir / "abc.pt.tmp").symlink_to(victim)

            def fake_save(obj, target):
                if hasattr(target, "write"):
                    target.write(obj._payload)
                else:
                    Path(target).write_bytes(obj._payload)

            cache = cache_mod.FeatureCache(str(cache_dir), max_bytes=0)
            with mock.patch.object(cache_mod.torch, "save", side_effect=fake_save):
                cache.put("abc", _FakeTensor(b"NEW_DATA"))

            self.assertEqual(victim.read_bytes(), b"KEEP")
            self.assertEqual((cache_dir / "abc.pt").read_bytes(), b"NEW_DATA")

    def test_put_cleans_up_temp_file_on_save_error(self) -> None:
        cache_mod = _load_cache_module()
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "cache"
            cache = cache_mod.FeatureCache(str(cache_dir), max_bytes=0)

            def failing_save(obj, target):
                if hasattr(target, "write"):
                    target.write(b"partial")
                else:
                    Path(target).write_bytes(b"partial")
                raise RuntimeError("disk full")

            with mock.patch.object(cache_mod.torch, "save", side_effect=failing_save):
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    cache.put("abc", _FakeTensor(b"DATA"))

            leftovers = [p.name for p in cache_dir.iterdir()]
            self.assertEqual(leftovers, [], f"leftover temp files after failure: {leftovers}")


if __name__ == "__main__":
    unittest.main()
