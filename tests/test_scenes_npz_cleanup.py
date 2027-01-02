import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "video" / "scenes.py"


class _FakeNpz:
    def __init__(self, arrays):
        self._arrays = arrays
        self.files = list(arrays.keys())
        self.entered = False
        self.exited = False
        self.closed = False

    def __getitem__(self, key):
        return self._arrays[key]

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        self.closed = True
        return False

    def close(self):
        self.closed = True


def _load_scenes_with_fake_npz(fake_npz):
    fake_np = types.ModuleType("numpy")
    fake_np.load = mock.Mock(return_value=fake_npz)

    fake_common = types.ModuleType("common")
    fake_common.ASSETS = Path("/tmp")
    fake_common.MONO = "DejaVu Sans Mono"
    fake_common.REPO = REPO_ROOT
    for name in ("image", "label", "load_json", "point_on"):
        setattr(fake_common, name, None)

    fake_manim = types.ModuleType("manim")

    fake_palette = types.ModuleType("palette")
    for name in ("BACKGROUND", "CLUSTERS", "CODE", "EMPHASIS", "LAYER", "OUTLIER", "SEED", "TEXT", "TEXT_DIM", "TOKEN"):
        setattr(fake_palette, name, None)

    fake_voiceover = types.ModuleType("voiceover")
    fake_voiceover.NarratedScene = object

    patched_modules = {
        "numpy": fake_np,
        "common": fake_common,
        "manim": fake_manim,
        "palette": fake_palette,
        "voiceover": fake_voiceover,
    }
    spec = importlib.util.spec_from_file_location("scenes_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched_modules):
        spec.loader.exec_module(mod)
    return mod, fake_np


class TestScenesCleanup(unittest.TestCase):
    def test_npz_handle_closed_after_import(self):
        arrays = {
            "image": [[[0, 0, 0]]],
            "coords": [[0.0, 0.0, 0.0]],
        }
        fake_npz = _FakeNpz(arrays)
        mod, fake_np = _load_scenes_with_fake_npz(fake_npz)

        fake_np.load.assert_called_once()
        self.assertTrue(fake_npz.entered, "np.load() result must be used as a context manager")
        self.assertTrue(fake_npz.exited, "np.load() context manager must be exited after reading")
        self.assertTrue(fake_npz.closed, "NpzFile handle must be closed after import")
        self.assertEqual(mod.DATA["image"], arrays["image"])
        self.assertEqual(mod.CAT, arrays["image"])
        self.assertEqual(mod.DATA["coords"], arrays["coords"])


if __name__ == "__main__":
    unittest.main()
