"""Regression tests for positive patch_size validation in featlens/adapters/base.py."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "base.py"


def _load_module():
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object
    torch_mod.nn = nn_mod

    spec = importlib.util.spec_from_file_location("featlens.adapters.base", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules, {"torch": torch_mod, "torch.nn": nn_mod, spec.name: mod}
    ):
        spec.loader.exec_module(mod)
        return mod


class TestInferPatchSizeValidation(unittest.TestCase):
    def test_accepts_positive_int_and_square_tuple(self):
        mod = _load_module()
        m1 = types.SimpleNamespace(patch_embed=types.SimpleNamespace(patch_size=14))
        m2 = types.SimpleNamespace(patch_embed=types.SimpleNamespace(patch_size=(16, 16)))
        m3 = types.SimpleNamespace(
            patch_embed=types.SimpleNamespace(
                patch_size=None, proj=types.SimpleNamespace(kernel_size=(8, 8))
            )
        )
        self.assertEqual(mod.infer_patch_size(m1), 14)
        self.assertEqual(mod.infer_patch_size(m2), 16)
        self.assertEqual(mod.infer_patch_size(m3), 8)

    def test_rejects_non_positive_patch_size(self):
        mod = _load_module()
        for bad in (0, -14, (0, 0), (-16, -16)):
            m = types.SimpleNamespace(patch_embed=types.SimpleNamespace(patch_size=bad))
            with self.assertRaisesRegex(ValueError, "Invalid patch size"):
                mod.infer_patch_size(m)

    def test_rejects_non_positive_kernel_size(self):
        mod = _load_module()
        for bad in (0, (-8, -8)):
            m = types.SimpleNamespace(
                patch_embed=types.SimpleNamespace(
                    patch_size=None, proj=types.SimpleNamespace(kernel_size=bad)
                )
            )
            with self.assertRaisesRegex(ValueError, "Invalid patch size"):
                mod.infer_patch_size(m)


if __name__ == "__main__":
    unittest.main()
