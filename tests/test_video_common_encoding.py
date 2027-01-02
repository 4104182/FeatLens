import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "video" / "common.py"


def _load_common():
    fake_np = types.ModuleType("numpy")
    fake_manim = types.ModuleType("manim")
    fake_manim.ImageMobject = object
    fake_manim.ManimColor = object
    fake_manim.Text = object
    fake_manim.config = types.SimpleNamespace(background_color=None)

    fake_palette = types.ModuleType("palette")
    fake_palette.BACKGROUND = "#000000"
    fake_palette.TEXT = "#FFFFFF"

    patched = {
        "numpy": fake_np,
        "manim": fake_manim,
        "palette": fake_palette,
    }
    spec = importlib.util.spec_from_file_location("video_common_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod


class TestVideoCommonLoadJson(unittest.TestCase):
    def test_load_json_passes_utf8_encoding(self):
        mod = _load_common()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.json"
            p.write_text('{"label": "café"}', encoding="utf-8")
            with mock.patch.object(Path, "read_text", autospec=True, wraps=Path.read_text) as spy:
                data = mod.load_json(p)
            self.assertEqual(data, {"label": "café"})
            spy.assert_called_once_with(p, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
