"""Regression tests verifying _make_montage closes image handles and matplotlib figures."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from featlens.batch import _make_montage


class _FakeAxis:
    def axis(self, *_args, **_kwargs) -> None:
        pass

    def imshow(self, _img) -> None:
        pass

    def set_title(self, *_args, **_kwargs) -> None:
        pass


class _FakeAxes:
    def __init__(self, count: int) -> None:
        self._items = [_FakeAxis() for _ in range(count)]

    def ravel(self):
        return self._items


class _FakeFigure:
    def __init__(self, fail_savefig: bool = False) -> None:
        self.fail_savefig = fail_savefig

    def tight_layout(self) -> None:
        pass

    def savefig(self, out, **_kwargs) -> None:
        if self.fail_savefig:
            raise RuntimeError("save failed")
        Path(out).write_bytes(b"png")


class _FakeImage:
    def __init__(self, path: str, tracker: list[tuple[str, bool]]) -> None:
        self.path = path
        self.tracker = tracker
        self.closed = False

    def copy(self):
        return self

    def close(self) -> None:
        self.closed = True
        self.tracker.append((self.path, True))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
        return False


def _make_fake_modules(*, fail_savefig: bool = False):
    opened: list[_FakeImage] = []
    closed_events: list[tuple[str, bool]] = []
    closed_figs: list[_FakeFigure] = []

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda _backend: None

    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda nrows, ncols, **_kw: (
        _FakeFigure(fail_savefig=fail_savefig),
        _FakeAxes(nrows * ncols),
    )
    fake_plt.close = lambda fig: closed_figs.append(fig)
    fake_mpl.pyplot = fake_plt

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")

    def fake_open(path):
        img = _FakeImage(str(path), closed_events)
        opened.append(img)
        return img

    fake_pil_image.open = fake_open
    fake_pil.Image = fake_pil_image

    modules = {
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_plt,
        "PIL": fake_pil,
        "PIL.Image": fake_pil_image,
    }
    return modules, opened, closed_figs


class TestMontageResourceCleanup(unittest.TestCase):
    def test_make_montage_closes_opened_images_and_figure(self) -> None:
        modules, opened, closed_figs = _make_fake_modules()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "montage.png"
            with mock.patch.dict(sys.modules, modules):
                _make_montage(["a.png", "b.png"], ["a", "b"], out)
            self.assertEqual(len(opened), 2)
            self.assertTrue(all(img.closed for img in opened), "Image.open handles were not closed")
            self.assertEqual(len(closed_figs), 1)
            self.assertTrue(out.exists())

    def test_make_montage_closes_figure_on_savefig_error(self) -> None:
        modules, opened, closed_figs = _make_fake_modules(fail_savefig=True)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "montage.png"
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, "save failed"):
                    _make_montage(["a.png"], ["a"], out)
            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)
            self.assertEqual(len(closed_figs), 1, "matplotlib figure leaked on savefig error")


if __name__ == "__main__":
    unittest.main()
