"""Regression tests for PIL handle and figure cleanup in examples/quickstart.py _resnet_gallery."""

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "examples" / "quickstart.py"


class _FakeAxis:
    def imshow(self, *args, **kwargs):
        pass

    def set_title(self, *args, **kwargs):
        pass

    def set_xticks(self, *args, **kwargs):
        pass

    def set_yticks(self, *args, **kwargs):
        pass

    def set_ylabel(self, *args, **kwargs):
        pass


class _FakeAxes:
    def __init__(self):
        self._grid = [[_FakeAxis() for _ in range(3)] for _ in range(2)]

    def __getitem__(self, key):
        r, c = key
        return self._grid[r][c]


class _FakeFig:
    def __init__(self, fail_savefig=False):
        self.fail_savefig = fail_savefig

    def tight_layout(self, **kwargs):
        pass

    def savefig(self, out, **kwargs):
        if self.fail_savefig:
            raise RuntimeError("savefig boom")


class _FakeImageHandle:
    def __init__(self, is_converted=False):
        self.is_converted = is_converted
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def convert(self, mode):
        return _FakeImageHandle(is_converted=True)


class _FakeTensor:
    def __getitem__(self, idx):
        return self

    def permute(self, *dims):
        return self


def _load_resnet_gallery(fail_savefig=False):
    raw_handles = []
    closed_figs = []
    fig = _FakeFig(fail_savefig=fail_savefig)

    plt_mod = types.ModuleType("matplotlib.pyplot")
    plt_mod.subplots = lambda *a, **kw: (fig, _FakeAxes())
    plt_mod.close = closed_figs.append
    mpl_pkg = types.ModuleType("matplotlib")
    mpl_pkg.pyplot = plt_mod

    image_mod = types.ModuleType("PIL.Image")

    def _open(path):
        h = _FakeImageHandle(is_converted=False)
        raw_handles.append(h)
        return h

    image_mod.open = _open
    pil_pkg = types.ModuleType("PIL")
    pil_pkg.Image = image_mod

    class _FakeExtractor:
        def __init__(self, *a, **kw):
            pass

        def transform(self, pil):
            return pil

        def denormalize(self, x):
            return x

        def load_images(self, paths):
            return paths

        def forward(self, x):
            return _FakeTensor()

    methods_ns = types.SimpleNamespace(colorize=lambda *a, **kw: None)

    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"), filename=str(MOD_PATH))
    func_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resnet_gallery"
    )
    mod_ast = ast.Module(body=[func_node], type_ignores=[])
    ns = {
        "IMAGES": Path("images"),
        "HERE": Path("."),
        "lm": object(),
        "FeatureExtractor": _FakeExtractor,
        "methods": methods_ns,
    }
    exec(compile(mod_ast, str(MOD_PATH), "exec"), ns)
    stubs = {
        "matplotlib": mpl_pkg,
        "matplotlib.pyplot": plt_mod,
        "PIL": pil_pkg,
        "PIL.Image": image_mod,
    }
    return ns["_resnet_gallery"], fig, closed_figs, raw_handles, stubs


class TestQuickstartResnetGalleryCleanup(unittest.TestCase):
    def test_closes_raw_pil_handles_and_fig_on_success(self):
        fn, fig, closed_figs, raw_handles, stubs = _load_resnet_gallery(fail_savefig=False)
        with mock.patch.dict(sys.modules, stubs):
            fn()
        self.assertEqual(closed_figs, [fig])
        self.assertEqual(len(raw_handles), 3)
        self.assertTrue(
            all(h.closed for h in raw_handles),
            "Original Image.open() handle was never closed (convert() ran before __enter__)",
        )

    def test_closes_fig_on_savefig_error(self):
        fn, fig, closed_figs, raw_handles, stubs = _load_resnet_gallery(fail_savefig=True)
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(RuntimeError, "savefig boom"):
                fn()
        self.assertEqual(closed_figs, [fig])
        self.assertTrue(all(h.closed for h in raw_handles))


if __name__ == "__main__":
    unittest.main()
