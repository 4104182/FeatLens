import importlib
import math
import sys
import types
import unittest
from unittest import mock


class _MinMaxResult:
    def __init__(self, values):
        self.values = values


class _FakeTensor:
    """Minimal 1D/2D tensor stub supporting the ops used in featlens.pca.get_robust_pca."""

    def __init__(self, data):
        if isinstance(data, _FakeTensor):
            data = data.data
        self.data = data

    def dim(self):
        if isinstance(self.data, list):
            if self.data and isinstance(self.data[0], list):
                return 2
            return 1
        return 0

    @property
    def shape(self):
        if self.dim() == 2:
            return (len(self.data), len(self.data[0]) if self.data else 0)
        if self.dim() == 1:
            return (len(self.data),)
        return ()

    def __len__(self):
        return len(self.data)

    def __matmul__(self, other):
        rows = []
        cols = len(other.data[0])
        for r in self.data:
            row = []
            for j in range(cols):
                row.append(sum(r[k] * other.data[k][j] for k in range(len(r))))
            rows.append(row)
        return _FakeTensor(rows)

    def _binary(self, other, fn):
        if isinstance(other, (int, float)):
            if self.dim() == 2:
                return _FakeTensor([[fn(x, other) for x in row] for row in self.data])
            return _FakeTensor([fn(x, other) for x in self.data])
        if self.dim() == 2 and other.dim() == 1:
            return _FakeTensor([[fn(x, o) for x, o in zip(row, other.data)] for row in self.data])
        if self.dim() == 1 and other.dim() == 1:
            return _FakeTensor([fn(x, o) for x, o in zip(self.data, other.data)])
        raise NotImplementedError

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b)

    def __lt__(self, other):
        if self.dim() == 1:
            return _FakeTensor([x < other for x in self.data])
        raise NotImplementedError

    def __getitem__(self, key):
        if isinstance(key, tuple) and key[0] is Ellipsis:
            col = key[1]
            return _FakeTensor([row[col] for row in self.data])
        if isinstance(key, tuple) and isinstance(key[0], slice) and isinstance(key[1], int):
            col = key[1]
            return _FakeTensor([row[col] for row in self.data])
        if isinstance(key, _FakeTensor) and key.dim() == 1:
            return _FakeTensor([row for row, m in zip(self.data, key.data) if m])
        raise NotImplementedError

    def min(self, dim=None):
        if dim == 0:
            ncols = len(self.data[0])
            return _MinMaxResult(_FakeTensor([min(row[j] for row in self.data) for j in range(ncols)]))
        return min(self.data) if self.dim() == 1 else min(x for row in self.data for x in row)

    def max(self, dim=None):
        if dim == 0:
            ncols = len(self.data[0])
            return _MinMaxResult(_FakeTensor([max(row[j] for row in self.data) for j in range(ncols)]))
        return max(self.data) if self.dim() == 1 else max(x for row in self.data for x in row)

    def sum(self):
        return sum(1 if isinstance(x, bool) and x else (0 if isinstance(x, bool) else x) for x in self.data)

    def bool(self):
        return _FakeTensor([bool(x) for x in self.data])

    def to(self, _other):
        return self


def _make_fake_torch(pca_calls):
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor

    def pca_lowrank(feats, q=3, niter=20):
        pca_calls.append(len(feats.data))
        if len(feats.data) < q:
            raise ValueError(f"pca_lowrank requires at least q={q} rows, got {len(feats.data)}")
        d = len(feats.data[0])
        basis = [[1.0 if i == j else 0.0 for j in range(q)] for i in range(d)]
        return (None, None, _FakeTensor(basis))

    def median(t, dim=0):
        ncols = len(t.data[0])
        meds = []
        for j in range(ncols):
            col = sorted(row[j] for row in t.data)
            meds.append(col[len(col) // 2])
        return _MinMaxResult(_FakeTensor(meds))

    fake_torch.pca_lowrank = pca_lowrank
    fake_torch.median = median
    fake_torch.abs = lambda t: _FakeTensor([[abs(x) for x in row] for row in t.data])
    fake_torch.ones_like = lambda t: _FakeTensor([1.0 for _ in t.data])
    fake_torch.tensor = lambda data: _FakeTensor(list(data))
    return fake_torch


class PcaRobustnessTests(unittest.TestCase):
    def _load_pca(self, fake_torch):
        sys.modules.pop("featlens.pca", None)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            return importlib.import_module("featlens.pca")

    def test_remove_first_component_handles_constant_features(self):
        calls = []
        fake_torch = _make_fake_torch(calls)
        pca_mod = self._load_pca(fake_torch)
        # All rows identical -> colors_max == colors_min -> division by zero without eps.
        feats = _FakeTensor([[1.0, 2.0, 3.0]] * 6)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _red, rgb_min, rgb_max = pca_mod.get_robust_pca(feats, m=2.0, remove_first_component=True)
        # No redundant second pca_lowrank pass when all rows are selected.
        self.assertEqual(calls, [6])
        self.assertTrue(all(math.isfinite(x) for x in rgb_min.data))
        self.assertTrue(all(math.isfinite(x) for x in rgb_max.data))

    def test_remove_first_component_falls_back_when_fg_mask_too_small(self):
        calls = []
        fake_torch = _make_fake_torch(calls)
        pca_mod = self._load_pca(fake_torch)
        # Only 1 row has normalized col 0 < 0.2 -> fewer than q=3 rows for pca_lowrank.
        feats = _FakeTensor([
            [0.0, 1.0, 0.0],
            [10.0, 2.0, 1.0],
            [10.0, 3.0, 2.0],
            [10.0, 4.0, 3.0],
            [10.0, 5.0, 4.0],
        ])
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _red, rgb_min, rgb_max = pca_mod.get_robust_pca(feats, m=2.0, remove_first_component=True)
        self.assertEqual(calls, [5])
        self.assertTrue(all(math.isfinite(x) for x in rgb_min.data))
        self.assertTrue(all(math.isfinite(x) for x in rgb_max.data))

    def test_remove_first_component_refits_when_enough_fg_rows(self):
        calls = []
        fake_torch = _make_fake_torch(calls)
        pca_mod = self._load_pca(fake_torch)
        feats = _FakeTensor([
            [0.0, 1.0, 0.0],
            [0.5, 2.0, 1.0],
            [1.0, 3.0, 2.0],
            [10.0, 4.0, 3.0],
            [10.0, 5.0, 4.0],
        ])
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            pca_mod.get_robust_pca(feats, m=2.0, remove_first_component=True)
        self.assertEqual(calls, [5, 3])


if __name__ == "__main__":
    unittest.main()
