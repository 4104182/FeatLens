"""Regression tests verifying attention._compose closes matplotlib figures on error and save."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeTensor:
    def permute(self, *_a):
        return self

    def unsqueeze(self, *_a):
        return self

    def float(self):
        return self

    def __getitem__(self, _i):
        return self

    def numpy(self):
        return 0.5


class _FakeEx:
    def transform(self, _p):
        return None

    def denormalize(self, _t):
        return None


class _FakeAxis:
    def imshow(self, _img) -> None:
        pass

    def set_title(self, *_a, **_k) -> None:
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


def _load_attention_module():
    stubs = {}
    for name in ("numpy", "torch", "torch.nn", "torch.nn.functional"):
        if name not in sys.modules:
            stubs[name] = types.ModuleType(name)
    if "numpy" in stubs:
        stubs["numpy"].ascontiguousarray = lambda x: x
        stubs["numpy"].clip = lambda x, _lo, _hi: x
    if "torch" in stubs:
        stubs["torch"].Tensor = object
        stubs["torch"].dtype = object
        stubs["torch"].from_numpy = lambda _x: _FakeTensor()
        nn = stubs.get("torch.nn", types.ModuleType("torch.nn"))
        fn = stubs.get("torch.nn.functional", types.ModuleType("torch.nn.functional"))
        fn.interpolate = lambda t, **_k: t
        nn.functional = fn
        stubs["torch"].nn = nn
    with mock.patch.dict(sys.modules, stubs):
        return importlib.import_module("featlens.attention")


def _fake_mpl_modules(closed_figs: list, *, fail_savefig: bool = False):
    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda _b: None
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *_a, **_k: (_FakeFigure(fail_savefig=fail_savefig), [_FakeAxis(), _FakeAxis()])
    fake_plt.close = lambda fig: closed_figs.append(fig)
    fake_mpl.pyplot = fake_plt
    return {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}


class TestAttentionResourceCleanup(unittest.TestCase):
    def test_compose_closes_figure_once_on_savefig_error(self) -> None:
        mod = _load_attention_module()
        closed_figs: list = []
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "attn.png"
            with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=True)):
                with self.assertRaisesRegex(RuntimeError, "save failed"):
                    mod._compose(_FakeEx(), None, None, "turbo", False, 0.5, -1, out)
        self.assertEqual(len(closed_figs), 1)

    def test_compose_closes_figure_once_on_save(self) -> None:
        mod = _load_attention_module()
        closed_figs: list = []
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "attn.png"
            with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=False)):
                ret = mod._compose(_FakeEx(), None, None, "turbo", False, 0.5, -1, out)
            self.assertEqual(ret, str(out))
            self.assertTrue(out.exists())
        self.assertEqual(len(closed_figs), 1)

    def test_compose_returns_open_figure_when_out_is_none(self) -> None:
        mod = _load_attention_module()
        closed_figs: list = []
        with mock.patch.dict(sys.modules, _fake_mpl_modules(closed_figs, fail_savefig=False)):
            fig = mod._compose(_FakeEx(), None, None, "turbo", False, 0.5, -1, None)
        self.assertIsInstance(fig, _FakeFigure)
        self.assertEqual(closed_figs, [])


if __name__ == "__main__":
    unittest.main()
