import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeImage:
    def __init__(self, name, n_frames=2):
        self.name = name
        self.n_frames = n_frames
        self.exited = False
        self.saved = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        return False

    def convert(self, mode):
        return self

    def resize(self, size, resample=None):
        return self

    def seek(self, idx):
        pass

    def save(self, path):
        self.saved.append(Path(path))


class _FakeArr:
    def __init__(self, data):
        self.data = data

    def __truediv__(self, other):
        return self


def _make_fake_modules(opened):
    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda x: _FakeArr(x)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    fake_pil = types.ModuleType("PIL")
    fake_image = types.ModuleType("PIL.Image")

    def fake_open(path):
        im = _FakeImage(str(path), n_frames=3)
        opened.append(im)
        return im

    fake_image.open = fake_open
    fake_image.LANCZOS = 1
    fake_image.NEAREST = 0
    fake_pil.Image = fake_image

    fake_ll = types.ModuleType("featlens")
    fake_ll.FeatureExtractor = object
    fake_ll.methods = object()

    class _FakeSim:
        shape = (1, 2, 2)

        def __getitem__(self, idx):
            return 0.9

    fake_ll.correspond = lambda *a, **kw: {
        "similarity": _FakeSim(),
        "matches": [[(0, 1)]],
    }

    return {
        "numpy": fake_np,
        "torch": fake_torch,
        "PIL": fake_pil,
        "PIL.Image": fake_image,
        "featlens": fake_ll,
    }


class PrepareScenesCleanupTests(unittest.TestCase):
    def _load(self, mods):
        sys.modules.pop("video.prepare_scenes", None)
        with mock.patch.dict(sys.modules, mods):
            return importlib.import_module("video.prepare_scenes")

    def test_correspondence_closes_pil_images(self):
        opened = []
        mods = _make_fake_modules(opened)
        mod = self._load(mods)
        with tempfile.TemporaryDirectory() as d:
            mod.OUT = Path(d)
            with mock.patch.dict(sys.modules, mods):
                mod.correspondence()

        self.assertEqual(len(opened), 2)
        self.assertTrue(all(im.exited for im in opened), f"Unclosed images: {[im.exited for im in opened]}")

    def test_vjepa_frames_closes_gif(self):
        opened = []
        mods = _make_fake_modules(opened)
        mod = self._load(mods)
        with tempfile.TemporaryDirectory() as d:
            mod.OUT = Path(d)
            with mock.patch.dict(sys.modules, mods):
                mod.vjepa_frames()

        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].exited, "GIF handle was not closed")
        self.assertEqual(len(opened[0].saved), 3)


if __name__ == "__main__":
    unittest.main()
