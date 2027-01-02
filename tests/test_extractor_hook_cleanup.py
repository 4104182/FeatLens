"""Regression tests for hook cleanup on partial failure in FeatureExtractor._register_hooks."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "extractor.py"


class _FakeHandle:
    def __init__(self, idx, removed_list):
        self.idx = idx
        self.removed_list = removed_list

    def remove(self):
        self.removed_list.append(self.idx)


class _FakeModule:
    def __init__(self, idx, removed_list, fail_register=False):
        self.idx = idx
        self.removed_list = removed_list
        self.fail_register = fail_register

    def register_forward_hook(self, fn):
        if self.fail_register:
            raise RuntimeError(f"hook register failed at {self.idx}")
        return _FakeHandle(self.idx, self.removed_list)


def _load_extractor_module():
    torch_mod = types.ModuleType("torch")
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float16 = "float16"
    torch_mod.dtype = type("dtype", (), {})
    torch_mod.Tensor = object

    nn_mod = types.ModuleType("torch.nn")

    class _Module:
        def __init__(self):
            pass

    nn_mod.Module = _Module
    torch_mod.nn = nn_mod

    pkg_mod = types.ModuleType("featlens")
    pkg_mod.__path__ = [str(MOD_PATH.parent)]

    class _LoadedModel:
        def __init__(self, model, num_blocks, patch_size, mode, hook_module_fn):
            self.model = model
            self.num_blocks = num_blocks
            self.patch_size = patch_size
            self.mean = (0.5, 0.5, 0.5)
            self.std = (0.5, 0.5, 0.5)
            self.mode = mode
            self.hook_module_fn = hook_module_fn
            self.name = "fake"

    adapters_mod = types.ModuleType("featlens.adapters")
    adapters_mod.LoadedModel = _LoadedModel
    adapters_mod.load_spec = lambda *args, **kwargs: None
    adapters_mod.real_index = lambda idx, n: idx if idx >= 0 else n + idx

    preprocess_mod = types.ModuleType("featlens.preprocess")
    preprocess_mod.build_transform = lambda *args, **kwargs: None
    preprocess_mod.denormalize = lambda *args, **kwargs: None

    tokens_mod = types.ModuleType("featlens.tokens")
    tokens_mod.tokens_to_grid = lambda *args, **kwargs: None

    stubs = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "featlens": pkg_mod,
        "featlens.adapters": adapters_mod,
        "featlens.preprocess": preprocess_mod,
        "featlens.tokens": tokens_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("featlens.extractor", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, _LoadedModel


class TestExtractorHookCleanup(unittest.TestCase):
    def test_removes_registered_hooks_when_hook_module_fn_fails(self):
        mod, LoadedModel = _load_extractor_module()
        removed = []

        def hook_module_fn(_model, idx):
            if idx == 1:
                raise RuntimeError("layer 1 missing")
            return _FakeModule(idx, removed)

        lm = LoadedModel(model=object(), num_blocks=2, patch_size=14, mode="hook", hook_module_fn=hook_module_fn)
        with self.assertRaisesRegex(RuntimeError, "layer 1 missing"):
            mod.FeatureExtractor(lm, layers=[0, 1], frozen=False)
        self.assertEqual(removed, [0], "Already-registered hook for layer 0 was leaked")

    def test_removes_registered_hooks_when_register_forward_hook_fails(self):
        mod, LoadedModel = _load_extractor_module()
        removed = []

        def hook_module_fn(_model, idx):
            return _FakeModule(idx, removed, fail_register=(idx == 1))

        lm = LoadedModel(model=object(), num_blocks=2, patch_size=14, mode="hook", hook_module_fn=hook_module_fn)
        with self.assertRaisesRegex(RuntimeError, "hook register failed at 1"):
            mod.FeatureExtractor(lm, layers=[0, 1], frozen=False)
        self.assertEqual(removed, [0], "Already-registered hook for layer 0 was leaked")


if __name__ == "__main__":
    unittest.main()
