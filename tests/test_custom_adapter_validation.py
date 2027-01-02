"""Regression tests for empty/non-sized hook_target validation in custom_adapter.load."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "custom_adapter.py"


def _load_module():
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object
    torch_mod.nn = nn_mod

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
    base_mod.infer_patch_size = lambda model: 14
    base_mod.real_index = lambda idx, n: idx if idx >= 0 else n + idx

    stubs = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "featlens": featlens_pkg,
        "featlens.adapters": adapters_pkg,
        "featlens.preprocess": preprocess_mod,
        "featlens.adapters.base": base_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("featlens.adapters.custom_adapter", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class _FakeModel:
    def __init__(self, blocks):
        self.blocks = blocks


class _IndexableNoLen:
    def __getitem__(self, idx):
        return idx


class TestCustomAdapterValidation(unittest.TestCase):
    def test_rejects_empty_hook_target(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "empty"):
            mod.load(_FakeModel([]), hook_target="blocks", patch_size=14)

    def test_rejects_unsized_hook_target(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "ModuleList"):
            mod.load(_FakeModel(_IndexableNoLen()), hook_target="blocks", patch_size=14)

    def test_accepts_non_empty_hook_target(self):
        mod = _load_module()
        lm = mod.load(_FakeModel(["b0", "b1"]), hook_target="blocks", patch_size=14)
        self.assertEqual(lm.num_blocks, 2)
        self.assertEqual(lm.hook_module_fn(_FakeModel(["b0", "b1"]), -1), "b1")


if __name__ == "__main__":
    unittest.main()
