import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "paper" / "make_figures.py"


class _FakeImage:
    def __init__(self, size=(100, 100)):
        self.size = size
        self.closed = False
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        self.closed = True
        return False

    def convert(self, mode):
        return _FakeImage(size=self.size)

    def resize(self, size, resample=None):
        return _FakeImage(size=size)

    def paste(self, im, box):
        pass

    def save(self, path, optimize=True):
        pass


class _FakeFont:
    def __init__(self, size):
        self.size = size

    def getbbox(self, text):
        return (0, 0, self.size, self.size)


def _load_make_figures(opened):
    fake_image_mod = types.ModuleType("PIL.Image")
    fake_image_mod.LANCZOS = 1

    def _open(path):
        im = _FakeImage(size=(200, 100))
        opened.append((str(path), im))
        return im

    fake_image_mod.open = _open
    fake_image_mod.new = lambda mode, size, color=None: _FakeImage(size=size)

    fake_draw_mod = types.ModuleType("PIL.ImageDraw")
    fake_draw_mod.Draw = lambda img: types.SimpleNamespace(text=lambda *a, **kw: None)

    fake_font_mod = types.ModuleType("PIL.ImageFont")
    fake_font_mod.truetype = lambda path, size: _FakeFont(size)

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_image_mod
    fake_pil.ImageDraw = fake_draw_mod
    fake_pil.ImageFont = fake_font_mod

    patched = {
        "PIL": fake_pil,
        "PIL.Image": fake_image_mod,
        "PIL.ImageDraw": fake_draw_mod,
        "PIL.ImageFont": fake_font_mod,
    }
    spec = importlib.util.spec_from_file_location("make_figures_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod


class TestMakeFiguresCleanup(unittest.TestCase):
    def test_add_input_closes_both_opened_images(self):
        opened = []
        mod = _load_make_figures(opened)
        mod.add_input(
            "examples/feat_peacock.png",
            "examples/images/peacock.jpg",
            "paper/feat_peacock.png",
            tile_top=58,
            tile_side=446,
            title_rows=(20, 48),
            gap=40,
        )
        self.assertEqual(len(opened), 2)
        for path, im in opened:
            with self.subTest(path=path):
                self.assertTrue(im.entered, f"{path} must be opened with a context manager")
                self.assertTrue(im.closed, f"{path} handle must be closed after use")


if __name__ == "__main__":
    unittest.main()
