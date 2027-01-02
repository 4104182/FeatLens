"""Regression tests for resource cleanup in examples/make_demo_gif.py."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "examples" / "make_demo_gif.py"


class _FakeAxis:
    def imshow(self, *args, **kwargs):
        pass

    def set_title(self, *args, **kwargs):
        pass

    def scatter(self, *args, **kwargs):
        pass

    def set_xticks(self, *args, **kwargs):
        pass

    def set_yticks(self, *args, **kwargs):
        pass


class _FakeFig:
    def __init__(self, fail_savefig=False):
        self.fail_savefig = fail_savefig

    def tight_layout(self):
        pass

    def savefig(self, buf, **kwargs):
        if self.fail_savefig:
            raise RuntimeError("savefig boom")
        buf.write(b"fake-png")


class _FakeImageHandle:
    def __init__(self):
        self.closed = False
        self.converted = object()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def convert(self, mode):
        return self.converted


def _load_module(fail_savefig=False):
    closed_figs = []
    opened_images = []

    matplotlib_mod = types.ModuleType("matplotlib")
    matplotlib_mod.use = lambda *args, **kwargs: None

    pyplot_mod = types.ModuleType("matplotlib.pyplot")
    fig = _FakeFig(fail_savefig=fail_savefig)
    pyplot_mod.subplots = lambda *args, **kwargs: (fig, [_FakeAxis(), _FakeAxis()])
    pyplot_mod.close = closed_figs.append

    numpy_mod = types.ModuleType("numpy")
    numpy_mod.clip = lambda x, *args, **kwargs: x
    numpy_mod.ascontiguousarray = lambda x: x

    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    functional_mod = types.ModuleType("torch.nn.functional")
    torch_mod.nn = nn_mod
    nn_mod.functional = functional_mod

    einops_mod = types.ModuleType("einops")
    einops_mod.rearrange = lambda x, *args, **kwargs: x

    pil_mod = types.ModuleType("PIL")
    pil_image_mod = types.ModuleType("PIL.Image")

    def _open_image(fp):
        handle = _FakeImageHandle()
        opened_images.append((fp, handle))
        return handle

    pil_image_mod.open = _open_image
    pil_image_mod.LANCZOS = 1
    pil_image_mod.ADAPTIVE = 1
    pil_mod.Image = pil_image_mod

    featlens_mod = types.ModuleType("featlens")
    featlens_mod.FeatureExtractor = object
    methods_mod = types.ModuleType("featlens.methods")
    methods_mod.cosine_colorbar = lambda *args, **kwargs: None
    featlens_mod.methods = methods_mod

    stubs = {
        "matplotlib": matplotlib_mod,
        "matplotlib.pyplot": pyplot_mod,
        "numpy": numpy_mod,
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": functional_mod,
        "einops": einops_mod,
        "PIL": pil_mod,
        "PIL.Image": pil_image_mod,
        "featlens": featlens_mod,
        "featlens.methods": methods_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("make_demo_gif_under_test", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._heatmap = lambda fb, seed: None
        return mod, fig, closed_figs, opened_images


class TestMakeDemoGifCleanup(unittest.TestCase):
    def test_frame_closes_fig_and_pil_on_success(self):
        mod, fig, closed_figs, opened_images = _load_module(fail_savefig=False)
        out = mod._frame(None, None, (0.5, 0.5))
        self.assertEqual(closed_figs, [fig])
        self.assertEqual(len(opened_images), 1)
        buf, handle = opened_images[0]
        self.assertTrue(handle.closed, "PIL Image from BytesIO was not closed")
        self.assertTrue(buf.closed, "BytesIO buffer was not closed")
        self.assertIs(out, handle.converted)

    def test_frame_closes_fig_on_savefig_error(self):
        mod, fig, closed_figs, opened_images = _load_module(fail_savefig=True)
        with self.assertRaisesRegex(RuntimeError, "savefig boom"):
            mod._frame(None, None, (0.5, 0.5))
        self.assertEqual(closed_figs, [fig])
        self.assertEqual(opened_images, [])


if __name__ == "__main__":
    unittest.main()
