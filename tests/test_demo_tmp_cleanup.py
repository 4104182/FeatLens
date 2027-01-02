import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


class _DummyError(RuntimeError):
    pass


class _DummyCtx:
    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def queue(self, **kw):
        pass


class _DummyComp:
    def __init__(self, *a, **kw):
        pass

    def change(self, *a, **kw):
        return self

    def click(self, *a, **kw):
        return self

    def select(self, *a, **kw):
        return self

    def then(self, *a, **kw):
        return self


def _make_fake_modules(visualize_fn=None, correspond_fn=None):
    fake_gr = types.ModuleType("gradio")
    fake_gr.Error = _DummyError
    fake_gr.SelectData = object
    fake_gr.Blocks = _DummyCtx
    fake_gr.Tab = _DummyCtx
    fake_gr.Row = _DummyCtx
    fake_gr.Column = _DummyCtx
    fake_gr.State = _DummyComp
    fake_gr.Image = _DummyComp
    fake_gr.Dropdown = _DummyComp
    fake_gr.Radio = _DummyComp
    fake_gr.Slider = _DummyComp
    fake_gr.Markdown = _DummyComp
    fake_gr.Button = _DummyComp
    fake_gr.Examples = _DummyComp
    fake_gr.update = lambda **kw: kw

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(open=lambda p: None)

    fake_ll = types.ModuleType("featlens")
    fake_ll.visualize = visualize_fn or (lambda *a, **kw: kw.get("out"))
    fake_ll.correspond = correspond_fn or (lambda *a, **kw: kw.get("out"))

    fake_reg = types.ModuleType("featlens.registry")
    fake_reg.BACKBONE_REGISTRY = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m"}

    return {
        "gradio": fake_gr,
        "PIL": fake_pil,
        "featlens": fake_ll,
        "featlens.registry": fake_reg,
    }


class DemoTmpCleanupTests(unittest.TestCase):
    def _load(self, mods):
        sys.modules.pop("demo.app", None)
        with mock.patch.dict(sys.modules, mods):
            return importlib.import_module("demo.app")

    def test_render_view_unlinks_tmp_png_on_error(self):
        created = []

        def fail_vis(*a, **kw):
            created.append(kw["out"])
            raise ValueError("boom")

        mods = _make_fake_modules(visualize_fn=fail_vis)
        app = self._load(mods)
        with mock.patch.dict(sys.modules, mods):
            with self.assertRaises(_DummyError):
                app.render_view("img.jpg", "dinov2_vits14", 0, "pca", 6, (0.5, 0.5))

        self.assertEqual(len(created), 1)
        try:
            self.assertFalse(Path(created[0]).exists(), f"leaked temp file: {created[0]}")
        finally:
            if Path(created[0]).exists():
                os.unlink(created[0])

    def test_render_correspond_unlinks_tmp_png_on_error(self):
        created = []

        def fail_corr(*a, **kw):
            created.append(kw["out"])
            raise ValueError("boom")

        mods = _make_fake_modules(correspond_fn=fail_corr)
        app = self._load(mods)
        with mock.patch.dict(sys.modules, mods):
            with self.assertRaises(_DummyError):
                app.render_correspond("a.jpg", "b.jpg", "dinov2_vits14", 0, (0.5, 0.5), 3)

        self.assertEqual(len(created), 1)
        try:
            self.assertFalse(Path(created[0]).exists(), f"leaked temp file: {created[0]}")
        finally:
            if Path(created[0]).exists():
                os.unlink(created[0])

    def test_render_happy_path_returns_existing_tmp_path(self):
        mods = _make_fake_modules()
        app = self._load(mods)
        with mock.patch.dict(sys.modules, mods):
            out = app.render_view("img.jpg", "dinov2_vits14", 0, "pca", 6, (0.5, 0.5))
        try:
            self.assertTrue(out.endswith(".png"))
            self.assertTrue(Path(out).exists())
        finally:
            if Path(out).exists():
                os.unlink(out)


if __name__ == "__main__":
    unittest.main()
