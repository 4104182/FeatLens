import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "backbones" / "load_maskfeat.py"


def _load_maskfeat(ckpt_value):
    fake_torch = types.ModuleType("torch")
    fake_torch.load = mock.Mock(return_value=ckpt_value)

    fake_common = types.ModuleType("common")
    fake_common.IMAGENET_MEAN = (0.485, 0.456, 0.406)
    fake_common.IMAGENET_STD = (0.229, 0.224, 0.225)
    fake_common.check_state_dict = mock.Mock()
    fake_common.cli = mock.Mock()
    fake_common.download = mock.Mock(return_value="/tmp/maskfeat_vitb16.pth")
    fake_common.resample_pos_embed = mock.Mock()

    fake_timm_adapter = types.ModuleType("featlens.adapters.timm_adapter")
    fake_timm_adapter.load = mock.Mock()

    fake_adapters = types.ModuleType("featlens.adapters")
    fake_adapters.timm_adapter = fake_timm_adapter

    fake_featlens = types.ModuleType("featlens")
    fake_featlens.__path__ = []
    fake_featlens.adapters = fake_adapters

    patched = {
        "torch": fake_torch,
        "common": fake_common,
        "featlens": fake_featlens,
        "featlens.adapters": fake_adapters,
        "featlens.adapters.timm_adapter": fake_timm_adapter,
    }
    spec = importlib.util.spec_from_file_location("load_maskfeat_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod, fake_timm_adapter


class TestLoadMaskfeatValidation(unittest.TestCase):
    def test_rejects_malformed_checkpoint_before_loading_model(self):
        for bad_ckpt in ([], {}, {"state_dict": "not-a-dict"}):
            with self.subTest(ckpt=bad_ckpt):
                mod, fake_timm_adapter = _load_maskfeat(bad_ckpt)
                with self.assertRaises(ValueError):
                    mod.load()
                fake_timm_adapter.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
