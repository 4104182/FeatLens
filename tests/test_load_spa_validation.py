import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "backbones" / "load_spa.py"


def _load_spa():
    fake_common = types.ModuleType("common")
    fake_common.IMAGENET_MEAN = (0.485, 0.456, 0.406)
    fake_common.IMAGENET_STD = (0.229, 0.224, 0.225)
    fake_common.check_state_dict = mock.Mock()
    fake_common.cli = mock.Mock()
    fake_common.resample_pos_embed = mock.Mock()

    fake_timm_adapter = types.ModuleType("featlens.adapters.timm_adapter")
    fake_timm_adapter.load = mock.Mock()

    fake_adapters = types.ModuleType("featlens.adapters")
    fake_adapters.timm_adapter = fake_timm_adapter

    fake_featlens = types.ModuleType("featlens")
    fake_featlens.__path__ = []
    fake_featlens.adapters = fake_adapters

    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.hf_hub_download = mock.Mock(return_value="/tmp/fake.safetensors")

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors_torch = types.ModuleType("safetensors.torch")
    fake_safetensors_torch.load_file = mock.Mock(return_value={})
    fake_safetensors.torch = fake_safetensors_torch

    patched = {
        "common": fake_common,
        "featlens": fake_featlens,
        "featlens.adapters": fake_adapters,
        "featlens.adapters.timm_adapter": fake_timm_adapter,
        "huggingface_hub": fake_hf_hub,
        "safetensors": fake_safetensors,
        "safetensors.torch": fake_safetensors_torch,
    }
    spec = importlib.util.spec_from_file_location("load_spa_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod, patched, fake_hf_hub, fake_safetensors_torch


class TestLoadSpaValidation(unittest.TestCase):
    def test_invalid_size_raises_value_error_before_download(self):
        mod, patched, fake_hf_hub, fake_safetensors_torch = _load_spa()
        for bad in ("xl", "../evil", ""):
            with self.subTest(size=bad):
                with mock.patch.dict(sys.modules, patched):
                    with self.assertRaises(ValueError):
                        mod.load(size=bad)
        fake_hf_hub.hf_hub_download.assert_not_called()
        fake_safetensors_torch.load_file.assert_not_called()


if __name__ == "__main__":
    unittest.main()
