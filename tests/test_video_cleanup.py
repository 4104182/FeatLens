"""Regression tests verifying video frame loading and filmstrip close handles/figures."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeImage:
    def __init__(self, path: str) -> None:
        self.path = path
        self.closed = False

    def convert(self, mode: str):
        return (self.path, mode)

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
        return False


class _FakeAxis:
    def imshow(self, _img) -> None:
        pass

    def set_xticks(self, _ticks) -> None:
        pass

    def set_yticks(self, _ticks) -> None:
        pass

    def set_title(self, *_args, **_kwargs) -> None:
        pass

    def set_ylabel(self, *_args, **_kwargs) -> None:
        pass


class _FakeFigure:
    def __init__(self, fail_savefig: bool = False) -> None:
        self.fail_savefig = fail_savefig

    def tight_layout(self) -> None:
        pass

    def savefig(self, out, **_kwargs) -> None:
        if self.fail_savefig:
            raise RuntimeError("save failed")
        Path(out).write_bytes(b"png")


def _load_video_module():
    stubs = {}
    for name in ("numpy", "torch", "torch.nn", "torch.nn.functional", "einops"):
        if name not in sys.modules:
            stubs[name] = types.ModuleType(name)
    if "numpy" in stubs:
        stubs["numpy"].ndarray = object
    if "torch" in stubs:
        stubs["torch"].Tensor = object
        stubs["torch"].dtype = object
        stubs["torch"].nn = stubs.get("torch.nn", types.ModuleType("torch.nn"))
        stubs["torch"].nn.functional = stubs.get("torch.nn.functional", types.ModuleType("torch.nn.functional"))
    if "einops" in stubs:
        stubs["einops"].rearrange = lambda x, _p: x
    with mock.patch.dict(sys.modules, stubs):
        return importlib.import_module("featlens.video")


class TestVideoResourceCleanup(unittest.TestCase):
    def test_load_frames_closes_image_handles(self) -> None:
        video_mod = _load_video_module()
        opened: list[_FakeImage] = []
        fake_pil = types.ModuleType("PIL")
        fake_pil_image = types.ModuleType("PIL.Image")

        def fake_open(path):
            img = _FakeImage(str(path))
            opened.append(img)
            return img

        fake_pil_image.open = fake_open
        fake_pil.Image = fake_pil_image

        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_pil_image}):
            frames = video_mod._load_frames(["f1.png", "f2.png"], n_frames=0)

        self.assertEqual(frames, [("f1.png", "RGB"), ("f2.png", "RGB")])
        self.assertEqual(len(opened), 2)
        self.assertTrue(all(img.closed for img in opened), "Image.open handles were not closed")

    def test_filmstrip_closes_figure_on_savefig_error(self) -> None:
        video_mod = _load_video_module()
        closed_figs: list[_FakeFigure] = []

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda _backend: None
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda n_rows, n_steps, **_kw: (
            _FakeFigure(fail_savefig=True),
            [[_FakeAxis() for _ in range(n_steps)] for _ in range(n_rows)],
        )
        fake_plt.close = lambda fig: closed_figs.append(fig)
        fake_mpl.pyplot = fake_plt

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "strip.png"
            with mock.patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}):
                with self.assertRaisesRegex(RuntimeError, "save failed"):
                    video_mod._filmstrip([[None]], ["0"], 1, out)

        self.assertEqual(len(closed_figs), 1, "matplotlib figure leaked on savefig error")


if __name__ == "__main__":
    unittest.main()
