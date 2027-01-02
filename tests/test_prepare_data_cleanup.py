"""Regression tests for mkdir(parents=True) and PIL cleanup in video/prepare_data.py."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "video" / "prepare_data.py"


class _FakeImageHandle:
    def __init__(self):
        self.closed = False
        self.saved_to = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def save(self, path):
        self.saved_to = Path(path)


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def permute(self, *dims):
        return self

    def reshape(self, *shape):
        return self

    def float(self):
        return self

    def __matmul__(self, other):
        return self

    def __sub__(self, other):
        return self

    def __add__(self, other):
        return self

    def __truediv__(self, other):
        return self

    def __lt__(self, other):
        return self

    def __gt__(self, other):
        return self

    def __or__(self, other):
        return self

    def clamp(self, *args):
        return self

    def min(self, dim):
        return types.SimpleNamespace(values=self)

    def max(self, dim):
        return types.SimpleNamespace(values=self)

    def any(self, dim):
        return self

    def sum(self):
        return 0

    def numpy(self):
        return self

    def __getitem__(self, item):
        return self


class _FakeArray:
    def __mul__(self, other):
        return self

    def clip(self, a, b):
        return self

    def astype(self, dtype):
        return self


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _load_module():
    handle = _FakeImageHandle()
    saved_npz = []

    np_mod = types.ModuleType("numpy")
    np_mod.uint8 = int
    np_mod.savez = lambda path, **kw: saved_npz.append(Path(path))

    torch_mod = types.ModuleType("torch")
    torch_mod.no_grad = lambda: _NoGrad()

    pil_mod = types.ModuleType("PIL")
    pil_image_mod = types.ModuleType("PIL.Image")
    pil_image_mod.fromarray = lambda arr: handle
    pil_mod.Image = pil_image_mod

    featlens_mod = types.ModuleType("featlens")

    class _FakeExtractor:
        def __init__(self, *args, **kwargs):
            pass

        def load_images(self, paths):
            return [_FakeTensor((3, 2, 2))]

        def __call__(self, x):
            return _FakeTensor((3, 2, 2))

        def denormalize(self, x):
            return _FakeArray()

    featlens_mod.FeatureExtractor = _FakeExtractor
    pca_mod = types.ModuleType("featlens.pca")
    pca_mod.get_robust_pca = lambda feats: (
        _FakeTensor((3, 3)),
        _FakeTensor((3,)),
        _FakeTensor((3,)),
    )

    stubs = {
        "numpy": np_mod,
        "torch": torch_mod,
        "PIL": pil_mod,
        "PIL.Image": pil_image_mod,
        "featlens": featlens_mod,
        "featlens.pca": pca_mod,
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("video_prepare_data", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, handle, saved_npz


class TestPrepareDataCleanup(unittest.TestCase):
    def test_creates_nested_assets_dir_and_closes_pil(self):
        mod, handle, saved_npz = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            nested_root = Path(tmp) / "missing_parent" / "video"
            with mock.patch.object(mod, "ROOT", nested_root):
                mod.main()
            self.assertEqual(saved_npz, [nested_root / "assets" / "cat_dino.npz"])
            self.assertEqual(handle.saved_to, nested_root / "assets" / "cat_224.png")
            self.assertTrue(handle.closed, "PIL Image from fromarray was not closed")


if __name__ == "__main__":
    unittest.main()
