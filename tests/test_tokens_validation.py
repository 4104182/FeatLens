"""Regression tests for batch and grid dimension validation in featlens/tokens.py."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "tokens.py"


class _FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def dim(self):
        return len(self.shape)

    def __getitem__(self, item):
        return self

    def detach(self):
        return self

    def permute(self, *dims):
        return self

    def reshape(self, *shape):
        return _FakeTensor(shape)

    def contiguous(self):
        return self


def _load_module():
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor

    with mock.patch.dict(sys.modules, {"torch": torch_mod}):
        spec = importlib.util.spec_from_file_location("featlens.tokens", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class TestTokensValidation(unittest.TestCase):
    def test_tokens_to_grid_rejects_mismatched_3d_batch(self):
        mod = _load_module()
        t = _FakeTensor((1, 5, 8))
        with self.assertRaisesRegex(ValueError, "expected batch 2, got 1"):
            mod.tokens_to_grid(t, batch=2, h_feat=2, w_feat=2, layer_idx=3)

    def test_tokens_to_grid_rejects_non_positive_grid(self):
        mod = _load_module()
        t = _FakeTensor((1, 4, 8))
        with self.assertRaisesRegex(ValueError, "positive"):
            mod.tokens_to_grid(t, batch=1, h_feat=0, w_feat=2)

    def test_tokens_to_spatiotemporal_rejects_mismatched_batch(self):
        mod = _load_module()
        t = _FakeTensor((1, 8, 8))
        with self.assertRaisesRegex(ValueError, "expected batch 2, got 1"):
            mod.tokens_to_spatiotemporal(t, batch=2, n_temporal=2, h_feat=2, w_feat=2, layer_idx=1)

    def test_tokens_to_spatiotemporal_rejects_non_positive_dims(self):
        mod = _load_module()
        t = _FakeTensor((1, 8, 8))
        with self.assertRaisesRegex(ValueError, "positive"):
            mod.tokens_to_spatiotemporal(t, batch=1, n_temporal=0, h_feat=2, w_feat=2)

    def test_valid_3d_inputs_succeed(self):
        mod = _load_module()
        grid, cls_tok = mod.tokens_to_grid(_FakeTensor((2, 5, 8)), batch=2, h_feat=2, w_feat=2)
        self.assertEqual(grid.shape, (2, 8, 2, 2))
        self.assertIsNotNone(cls_tok)
        st = mod.tokens_to_spatiotemporal(
            _FakeTensor((2, 8, 8)), batch=2, n_temporal=2, h_feat=2, w_feat=2
        )
        self.assertEqual(st.shape, (2, 2, 2, 2, 8))


if __name__ == "__main__":
    unittest.main()
