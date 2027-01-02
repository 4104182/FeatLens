"""Regression tests for resolve_mean_std validation in featlens/preprocess.py."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "preprocess.py"


def _load_module():
    numpy_mod = types.ModuleType("numpy")
    numpy_mod.ndarray = object
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = object

    with mock.patch.dict(sys.modules, {"numpy": numpy_mod, "torch": torch_mod}):
        spec = importlib.util.spec_from_file_location("featlens.preprocess", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class TestResolveMeanStdValidation(unittest.TestCase):
    def test_accepts_valid_custom_pair(self):
        mod = _load_module()
        mean, std = mod.resolve_mean_std(([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]))
        self.assertEqual(mean, [0.5, 0.5, 0.5])
        self.assertEqual(std, [0.25, 0.25, 0.25])

    def test_rejects_zero_or_negative_std(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "std must be finite and > 0"):
            mod.resolve_mean_std(([0.5, 0.5, 0.5], [0.5, 0.0, 0.5]))
        with self.assertRaisesRegex(ValueError, "std must be finite and > 0"):
            mod.resolve_mean_std(([0.5, 0.5, 0.5], [0.5, -0.1, 0.5]))

    def test_rejects_non_finite_values(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "finite"):
            mod.resolve_mean_std(([float("nan"), 0.5, 0.5], [0.5, 0.5, 0.5]))
        with self.assertRaisesRegex(ValueError, "finite"):
            mod.resolve_mean_std(([0.5, 0.5, 0.5], [float("inf"), 0.5, 0.5]))

    def test_rejects_mismatched_or_empty_lengths(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "same length"):
            mod.resolve_mean_std(([0.5, 0.5], [0.5, 0.5, 0.5]))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            mod.resolve_mean_std(([], []))

    def test_rejects_non_sequence_elements(self):
        mod = _load_module()
        with self.assertRaisesRegex(ValueError, "Unsupported normalization spec"):
            mod.resolve_mean_std((0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
