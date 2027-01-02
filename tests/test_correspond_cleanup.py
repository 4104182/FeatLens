"""Regression tests verifying correspond._compose_triple closes figures on error and save."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeAxis:
    def imshow(self, _img) -> None:
        pass

    def set_title(self, *_a, **_k) -> None:
        pass

    def scatter(self, *_a, **_k) -> None:
        pass

    def set_xticks(self, _t) -> None:
        pass

    def set_yticks(self, _t) -> None:
        pass


class _FakeFigure:
    def __init__(self, fail_savefig: bool = False) -> None:
        self.fail_savefig = fail_savefig

    def tight_layout(self) -> None:
        pass

    def savefig(self, out, **_k) -> None:
        if self.fail_savefig:
            raise RuntimeError("save failed")
        Path(out).write_bytes(b"png")


def _load_correspond_module():
    stubs = {}
    for name in ("numpy", "torch", "torch.nn", "torch.nn.functional", "einops"):
        if name not in sys.modules:
            stubs[name] = types.ModuleType(name)
    if "numpy" in stubs:
        stubs["numpy"].ndarray = object
        stubs["numpy"].clip = lambda x, _lo, _hi: x
    if "torch" in stubs:
        stubs["torch"].Tensor = object
        stubs["torch"].dtype = object
        stubs["torch"].nn = stubs.get("torch.nn", types.ModuleType("torch.nn"))
        stubs["torch"].nn.functional = stubs.get("torch.nn.functional", types.ModuleType("torch.nn.functional"))
    if "einops" in stubs:
        stubs["einops"].rearrange = lambda x, _p: x
    with mock.patch.dict(sys.modules, stubs):
        return importlib.import_module("featlens.correspond")


def _fake_mpl_modules(closed_figs: list, *, fail_savefig: bool = False):
    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda _b: None
    fake_pe = types.ModuleType("matplotlib.patheffects")
    fake_pe.withStroke = lambda **_k: None
    fake_patches = types.ModuleType("matplotlib.patches")
    fake_patches.ConnectionPatch = object
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.get_cmap = lambda _n: (lambda _i: "red")
    fake_plt.subplots = lambda *_a, **_k: (_FakeFigure(fail_savefig=fail_savefig), [_FakeAxis(), _FakeAxis(), _FakeAxis()])
    fake_plt.close = lambda fig: closed_figs.append(fig)
    fake_mpl.pyplot = fake_plt
    fake_mpl.patheffects = fake_pe
    fake_mpl.patches = fake_patches
    return {
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_plt,
        "matplotlib.patheffects": fake_pe,
        "matplotlib.patches": fake_patches,
    }


class TestCorrespondResourceCleanup(unittest.TestCase):
    def test_compose_triple_closes_figure_once_on_savefig_error(self) -> None:
        mod = _load_correspond_module()
        closed_figs: list = []
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "corr.png"
            with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=True)):
                with self.assertRaisesRegex(RuntimeError, "save failed"):
                    mod._compose_triple(None, None, None, [((0, 0), [])], (1, 1), 10, False, out)
        self.assertEqual(len(closed_figs), 1)

    def test_compose_triple_closes_figure_once_on_save(self) -> None:
        mod = _load_correspond_module()
        closed_figs: list = []
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "corr.png"
            with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=False)):
                ret = mod._compose_triple(None, None, None, [((0, 0), [])], (1, 1), 10, False, out)
            self.assertEqual(ret, str(out))
            self.assertTrue(out.exists())
        self.assertEqual(len(closed_figs), 1)

    def test_compose_triple_returns_open_figure_when_out_is_none(self) -> None:
        mod = _load_correspond_module()
        closed_figs: list = []
        with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=False)):
            fig = mod._compose_triple(None, None, None, [((0, 0), [])], (1, 1), 10, False, None)
        self.assertIsInstance(fig, _FakeFigure)
        self.assertEqual(closed_figs, [])


if __name__ == "__main__":
    unittest.main()
