import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "backbones" / "load_croco.py"


def _load_croco():
    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = object
    fake_torch.nn = fake_nn
    fake_torch.load = mock.Mock()

    fake_common = types.ModuleType("common")
    fake_common.cli = mock.Mock()
    fake_common.download = mock.Mock()
    fake_common.norm2_hook = mock.Mock()
    fake_common.require_repo = mock.Mock(return_value="/tmp/fake_croco")

    fake_external_adapter = types.ModuleType("featlens.adapters.external_adapter")
    fake_external_adapter.load = mock.Mock()

    fake_adapters = types.ModuleType("featlens.adapters")
    fake_adapters.external_adapter = fake_external_adapter

    fake_featlens = types.ModuleType("featlens")
    fake_featlens.__path__ = []
    fake_featlens.adapters = fake_adapters

    patched = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "common": fake_common,
        "featlens": fake_featlens,
        "featlens.adapters": fake_adapters,
        "featlens.adapters.external_adapter": fake_external_adapter,
    }
    spec = importlib.util.spec_from_file_location("load_croco_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod, fake_common, fake_external_adapter


class TestLoadCrocoValidation(unittest.TestCase):
    def test_invalid_version_raises_value_error_before_require_repo(self):
        mod, fake_common, fake_external_adapter = _load_croco()
        for bad in ("v3", "", "invalid"):
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    mod.load(version=bad)
        fake_common.require_repo.assert_not_called()
        fake_external_adapter.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
