"""Regression tests for patch_size validation in hf_adapter.load."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "hf_adapter.py"


class _FakeModel:
    def __init__(self, patch_size):
        self.config = types.SimpleNamespace(
            hidden_size=64,
            num_hidden_layers=4,
            patch_size=patch_size,
        )

    def eval(self):
        return self


def _load_with_patch_size(patch_size):
    model = _FakeModel(patch_size)

    transformers_mod = types.ModuleType("transformers")
    auto_model = types.SimpleNamespace(from_pretrained=lambda identifier: model)
    auto_proc = types.SimpleNamespace(
        from_pretrained=lambda identifier: types.SimpleNamespace(
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        )
    )
    transformers_mod.AutoModel = auto_model
    transformers_mod.AutoImageProcessor = auto_proc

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

    stubs = {
        "transformers": transformers_mod,
        "featlens": featlens_pkg,
        "featlens.adapters": adapters_pkg,
        "featlens.preprocess": preprocess_mod,
        "featlens.adapters.base": base_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("featlens.adapters.hf_adapter", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, stubs


class TestHfAdapterPatchSize(unittest.TestCase):
    def test_accepts_square_tuple_patch_size(self):
        mod, stubs = _load_with_patch_size((14, 14))
        with mock.patch.dict(sys.modules, stubs):
            lm = mod.load("fake/hf-vit")
        self.assertEqual(lm.patch_size, 14)

    def test_rejects_non_square_tuple_patch_size(self):
        mod, stubs = _load_with_patch_size((14, 16))
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "square patch sizes"):
                mod.load("fake/hf-vit")

    def test_rejects_non_positive_patch_size(self):
        mod, stubs = _load_with_patch_size(0)
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "Invalid patch size"):
                mod.load("fake/hf-vit")

    def test_rejects_none_patch_size(self):
        mod, stubs = _load_with_patch_size(None)
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "Could not infer patch size"):
                mod.load("fake/hf-vit")


if __name__ == "__main__":
    unittest.main()
