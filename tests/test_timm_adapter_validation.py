"""Regression tests for empty/unsized .blocks validation in timm_adapter.load."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "timm_adapter.py"


class _FakeModel:
    def __init__(self, blocks):
        self.blocks = blocks
        self.embed_dim = 64
        self.num_features = 64

    def eval(self):
        return self


def _load_with_model(model):
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object
    torch_mod.nn = nn_mod

    timm_mod = types.ModuleType("timm")
    timm_mod.create_model = lambda identifier, pretrained=True, img_size=None: model
    timm_data_mod = types.ModuleType("timm.data")
    timm_data_mod.resolve_model_data_config = lambda m: {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    }
    timm_mod.data = timm_data_mod

    featlens_pkg = types.ModuleType("featlens")
    featlens_pkg.__path__ = [str(MOD_PATH.parent.parent)]
    adapters_pkg = types.ModuleType("featlens.adapters")
    adapters_pkg.__path__ = [str(MOD_PATH.parent)]

    preprocess_mod = types.ModuleType("featlens.preprocess")
    preprocess_mod.IMAGENET_MEAN = (0.485, 0.456, 0.406)
    preprocess_mod.IMAGENET_STD = (0.229, 0.224, 0.225)

    class _LoadedModel:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    base_mod = types.ModuleType("featlens.adapters.base")
    base_mod.LoadedModel = _LoadedModel
    base_mod.infer_patch_size = lambda m: 16
    base_mod.real_index = lambda idx, n: idx if idx >= 0 else n + idx

    stubs = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "timm": timm_mod,
        "timm.data": timm_data_mod,
        "featlens": featlens_pkg,
        "featlens.adapters": adapters_pkg,
        "featlens.preprocess": preprocess_mod,
        "featlens.adapters.base": base_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("featlens.adapters.timm_adapter", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, stubs


class TestTimmAdapterValidation(unittest.TestCase):
    def test_rejects_empty_blocks(self):
        mod, stubs = _load_with_model(_FakeModel([]))
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "empty"):
                mod.load("fake_vit")

    def test_rejects_unsized_blocks(self):
        mod, stubs = _load_with_model(_FakeModel(object()))
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "no `\\.blocks`"):
                mod.load("fake_vit")

    def test_accepts_non_empty_blocks(self):
        b0 = types.SimpleNamespace(norm2="n0")
        b1 = types.SimpleNamespace(norm2="n1")
        model = _FakeModel([b0, b1])
        mod, stubs = _load_with_model(model)
        with mock.patch.dict(sys.modules, stubs):
            lm = mod.load("fake_vit")
        self.assertEqual(lm.num_blocks, 2)
        self.assertEqual(lm.hook_module_fn(model, -1), "n1")


if __name__ == "__main__":
    unittest.main()
