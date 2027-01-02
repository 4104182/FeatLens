import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "quickstart.py"


def _load_video_filmstrip(namespace):
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))
    func_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_video_filmstrip"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(MODULE_PATH), "exec"), namespace)
    return namespace["_video_filmstrip"]


class _FakeImage:
    def __init__(self, size=(100, 100)):
        self.size = size
        self.entered = False
        self.closed = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def convert(self, mode):
        return _FakeImage(size=self.size)

    def crop(self, box):
        return _FakeImage(size=(box[2] - box[0], box[3] - box[1]))

    def save(self, path, **kw):
        pass

    def resize(self, size, resample=None):
        return _FakeImage(size=size)


class _FakeArray:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, idx):
        return _FakeArray(self.shape[1:])

    def __truediv__(self, other):
        return self

    def __mul__(self, other):
        return self

    def astype(self, dtype):
        return self


class TestQuickstartVideoFilmstripCleanup(unittest.TestCase):
    def test_closes_source_image_handle(self):
        opened = []

        fake_image_mod = types.ModuleType("PIL.Image")
        fake_image_mod.LANCZOS = 1

        def _open(path):
            im = _FakeImage(size=(200, 100))
            opened.append(im)
            return im

        fake_image_mod.open = _open
        fake_image_mod.fromarray = lambda arr: _FakeImage(size=(16, 16))

        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = fake_image_mod

        fake_np = types.ModuleType("numpy")
        fake_np.float32 = float
        fake_np.uint8 = int
        fake_np.asarray = lambda x, dtype=None: _FakeArray((1, 6, 16, 16, 3))
        fake_np.ones = lambda shape, dtype=None: _FakeArray(shape)
        fake_np.concatenate = lambda arrs, axis=1: _FakeArray((16, 38, 3))
        fake_np.clip = lambda a, lo, hi: a

        fake_ll = types.SimpleNamespace(
            video=mock.Mock(return_value={"frames_rgb": None})
        )

        ns = {
            "Path": Path,
            "IMAGES": Path("/tmp"),
            "HERE": Path("/tmp"),
            "ll": fake_ll,
        }
        fn = _load_video_filmstrip(ns)
        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_image_mod, "numpy": fake_np}):
            fn()

        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].entered, "Image.open() must be used as a context manager")
        self.assertTrue(opened[0].closed, "Raw source PIL handle must be closed")


if __name__ == "__main__":
    unittest.main()
