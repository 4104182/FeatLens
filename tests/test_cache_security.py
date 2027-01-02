"""Security and atomicity regression tests for featlens.cache.FeatureCache."""
from __future__ import annotations

import importlib
import importlib.util
import os
import pickle
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

CACHE_PATH = Path(__file__).resolve().parent.parent / "featlens" / "cache.py"


def _load_cache_module():
    """Import featlens.cache using real torch if available, else a minimal stub."""
    try:
        import torch  # noqa: F401
        return importlib.import_module("featlens.cache")
    except ModuleNotFoundError:
        fake = types.ModuleType("torch")

        class _Tensor:
            def __init__(self, data):
                self._data = data

            def detach(self):
                return self

            def cpu(self):
                return self

            def __eq__(self, other):
                return isinstance(other, _Tensor) and self._data == other._data

        def _save(obj, f):
            if hasattr(f, "write"):
                pickle.dump(obj, f)
            else:
                with open(f, "wb") as fh:
                    pickle.dump(obj, fh)

        def _load(f, map_location=None, weights_only=False):
            if not weights_only:
                raise AssertionError("weights_only=True is required")
            if hasattr(f, "read"):
                return pickle.load(f)
            with open(f, "rb") as fh:
                return pickle.load(fh)

        fake.Tensor = _Tensor
        fake.save = _save
        fake.load = _load
        spec = importlib.util.spec_from_file_location("_featlens_cache_under_test", CACHE_PATH)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"torch": fake}):
            spec.loader.exec_module(mod)
        return mod


cache_mod = _load_cache_module()


class _Box:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self


class TestFeatureCacheSecurity(unittest.TestCase):
    def test_rejects_traversal_and_invalid_keys(self):
        with tempfile.TemporaryDirectory() as td:
            fc = cache_mod.FeatureCache(td)
            for bad in ("", "..", "../escape", "sub/key", r"sub\key", ".hidden", "a\x00b"):
                with self.subTest(key=bad):
                    with self.assertRaises(ValueError):
                        fc.get(bad)
                    with self.assertRaises(ValueError):
                        fc.put(bad, _Box(1))

    def test_put_ignores_predictable_tmp_symlink_and_uses_0600(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim.txt"
            victim.write_text("KEEP_ME", encoding="utf-8")

            cache_dir = root / "cache"
            fc = cache_mod.FeatureCache(str(cache_dir))
            (cache_dir / "abc.pt.tmp").symlink_to(victim)

            fc.put("abc", _Box("ok"))
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP_ME")
            if os.name == "posix":
                mode = stat.S_IMODE((cache_dir / "abc.pt").stat().st_mode)
                self.assertEqual(mode, 0o600)

    def test_put_cleans_up_temp_file_on_save_error(self):
        with tempfile.TemporaryDirectory() as td:
            fc = cache_mod.FeatureCache(td)
            with mock.patch.object(cache_mod.torch, "save", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    fc.put("failing", _Box("x"))
            leftovers = list(Path(td).glob("*.tmp"))
            self.assertEqual(leftovers, [])

    def test_get_refuses_symlink_entry(self):
        if os.name != "posix":
            self.skipTest("O_NOFOLLOW test requires POSIX")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside.pt"
            outside.write_bytes(pickle.dumps("secret"))

            cache_dir = root / "cache"
            fc = cache_mod.FeatureCache(str(cache_dir))
            (cache_dir / "linked.pt").symlink_to(outside)

            self.assertIsNone(fc.get("linked"))


if __name__ == "__main__":
    unittest.main()
