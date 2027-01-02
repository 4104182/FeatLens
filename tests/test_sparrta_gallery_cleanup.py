"""Regression tests for figure and PIL handle cleanup in examples/sparrta_gallery.py."""

import ast
import types
import unittest
from pathlib import Path

MOD_PATH = Path(__file__).resolve().parent.parent / "examples" / "sparrta_gallery.py"


class _FakeAxis:
    def imshow(self, *args, **kwargs):
        pass

    def set_title(self, *args, **kwargs):
        pass

    def set_xticks(self, *args, **kwargs):
        pass

    def set_yticks(self, *args, **kwargs):
        pass


class _FakeAxesArray:
    def __init__(self, n):
        self._axes = [_FakeAxis() for _ in range(n)]

    def ravel(self):
        return self._axes


class _FakeFig:
    def __init__(self, fail_savefig=False):
        self.fail_savefig = fail_savefig

    def tight_layout(self, **kwargs):
        pass

    def savefig(self, out, **kwargs):
        if self.fail_savefig:
            raise RuntimeError("savefig failed")


class _FakeImageHandle:
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def convert(self, mode):
        return self


def _load_figure(fail_savefig=False, n_tiles=13):
    closed_figs = []
    opened = []
    fig = _FakeFig(fail_savefig=fail_savefig)
    axes = _FakeAxesArray(14)

    plt_ns = types.SimpleNamespace(
        subplots=lambda *a, **kw: (fig, axes),
        close=closed_figs.append,
    )
    image_ns = types.SimpleNamespace(
        open=lambda path: (opened.append(h := _FakeImageHandle()) or h),
    )
    np_ns = types.SimpleNamespace(asarray=lambda x: x)

    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"), filename=str(MOD_PATH))
    func_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "figure")
    mod_ast = ast.Module(body=[func_node], type_ignores=[])
    ns = {
        "plt": plt_ns,
        "Image": image_ns,
        "np": np_ns,
        "Path": Path,
        "SCENES": {"bridge": Path("bridge.jpg")},
    }
    exec(compile(mod_ast, str(MOD_PATH), "exec"), ns)
    tiles = [(f"m{i}", None) for i in range(n_tiles)]
    return ns["figure"], fig, closed_figs, opened, tiles


class TestSparrtaGalleryCleanup(unittest.TestCase):
    def test_closes_fig_and_pil_on_success(self):
        figure, fig, closed_figs, opened, tiles = _load_figure(fail_savefig=False)
        figure("bridge", tiles, Path("out.png"))
        self.assertEqual(closed_figs, [fig])
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed, "PIL Image handle was not closed")

    def test_closes_fig_and_pil_on_savefig_error(self):
        figure, fig, closed_figs, opened, tiles = _load_figure(fail_savefig=True)
        with self.assertRaisesRegex(RuntimeError, "savefig failed"):
            figure("bridge", tiles, Path("out.png"))
        self.assertEqual(closed_figs, [fig])
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed, "PIL Image handle was not closed")


if __name__ == "__main__":
    unittest.main()
