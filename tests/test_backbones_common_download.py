import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "backbones" / "common.py"


def _load_common():
    fake_torch = types.ModuleType("torch")
    fake_torch.hub = types.SimpleNamespace(download_url_to_file=mock.Mock())
    fake_torch.nn = types.SimpleNamespace(Module=object)

    fake_preprocess = types.ModuleType("featlens.preprocess")
    fake_preprocess.IMAGENET_MEAN = (0.485, 0.456, 0.406)
    fake_preprocess.IMAGENET_STD = (0.229, 0.224, 0.225)

    fake_featlens = types.ModuleType("featlens")
    fake_featlens.__path__ = []

    patched = {
        "torch": fake_torch,
        "featlens": fake_featlens,
        "featlens.preprocess": fake_preprocess,
    }
    spec = importlib.util.spec_from_file_location("backbones_common_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod, fake_torch


class TestBackbonesCommonDownload(unittest.TestCase):
    def test_rejects_path_traversal_and_absolute_filenames(self):
        mod, fake_torch = _load_common()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"FEATLENS_CACHE": tmp}):
                for bad in ("../escape.pt", "sub/model.pt", "/tmp/evil.pt", "..", ".", ""):
                    with self.subTest(filename=bad):
                        with self.assertRaises(ValueError):
                            mod.download("https://example.com/model.pt", bad)
                fake_torch.hub.download_url_to_file.assert_not_called()

    def test_allows_plain_filename_inside_cache_dir(self):
        mod, fake_torch = _load_common()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"FEATLENS_CACHE": tmp}):
                dest = mod.download("https://example.com/model.pt", "model.pt")
                self.assertEqual(dest, Path(tmp) / "model.pt")
                fake_torch.hub.download_url_to_file.assert_called_once_with(
                    "https://example.com/model.pt", str(Path(tmp) / "model.pt"), progress=True
                )


if __name__ == "__main__":
    unittest.main()
