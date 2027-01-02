import importlib
import math
import sys
import types
import unittest
from unittest import mock


class _MinResult:
    def __init__(self, values):
        self.values = values


class _FakeTensor:
    def __init__(self, data):
        self.data = data

    def dim(self):
        if isinstance(self.data, list):
            if self.data and isinstance(self.data[0], list):
                if self.data[0] and isinstance(self.data[0][0], list):
                    return 3
                return 2
            return 1
        return 0

    @property
    def shape(self):
        d = self.dim()
        if d == 3:
            return (len(self.data), len(self.data[0]), len(self.data[0][0]))
        if d == 2:
            return (len(self.data), len(self.data[0]))
        if d == 1:
            return (len(self.data),)
        return ()

    def reshape(self, *shape):
        flat = []
        def _flatten(x):
            if isinstance(x, list):
                for item in x:
                    _flatten(item)
            else:
                flat.append(x)
        _flatten(self.data)
        if len(shape) == 2:
            r, c = shape
            return _FakeTensor([flat[i * c : (i + 1) * c] for i in range(r)])
        if len(shape) == 3:
            h, w, d = shape
            return _FakeTensor([
                [flat[(i * w + j) * d : (i * w + j + 1) * d] for j in range(w)]
                for i in range(h)
            ])
        raise NotImplementedError(shape)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def __getitem__(self, idx):
        if isinstance(idx, _FakeTensor):
            if idx.data and isinstance(idx.data[0], bool):
                return _FakeTensor([row for row, m in zip(self.data, idx.data) if m])
            return _FakeTensor([self.data[i] for i in idx.data])
        return self.data[idx]

    def __setitem__(self, idx, val):
        self.data[idx] = val.data if isinstance(val, _FakeTensor) else val

    def __pow__(self, power):
        if self.dim() == 1:
            return _FakeTensor([x ** power for x in self.data])
        raise NotImplementedError

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return _FakeTensor([x / other for x in self.data])
        raise NotImplementedError

    def __eq__(self, other):
        if isinstance(other, int):
            return _FakeTensor([x == other for x in self.data])
        return self.data == (other.data if isinstance(other, _FakeTensor) else other)

    def min(self, dim=1):
        return _MinResult(_FakeTensor([min(row) for row in self.data]))

    def sum(self):
        return sum(self.data)

    def argmin(self, dim=1):
        return _FakeTensor([min(range(len(row)), key=row.__getitem__) for row in self.data])

    def any(self):
        return any(self.data)

    def mean(self, dim=0):
        ncols = len(self.data[0])
        return _FakeTensor([sum(row[j] for row in self.data) / len(self.data) for j in range(ncols)])


class _FakeGenerator:
    def __init__(self, device="cpu"):
        pass

    def manual_seed(self, seed):
        return self


def _make_fake_modules():
    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda x: x

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.long = int
    fake_torch.Generator = _FakeGenerator
    fake_torch.randint = lambda low, high, size, generator=None: _FakeTensor([0])

    def cdist(x, centers):
        out = []
        for row in x.data:
            dists = []
            for c in centers.data:
                dists.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(row, c))))
            out.append(dists)
        return _FakeTensor(out)

    def multinomial(probs, num_samples, generator=None):
        total = sum(probs.data)
        if total <= 0:
            raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
        idx = max(range(len(probs.data)), key=probs.data.__getitem__)
        return _FakeTensor([idx])

    fake_torch.cdist = cdist
    fake_torch.multinomial = multinomial
    fake_torch.cat = lambda seq, dim=0: _FakeTensor(sum((t.data for t in seq), []))
    fake_torch.zeros = lambda n, dtype=None: _FakeTensor([0 for _ in range(n)])
    fake_torch.equal = lambda a, b: a.data == b.data

    fake_pca = types.ModuleType("featlens.pca")
    fake_pca.get_pca_map = lambda *a, **kw: None
    fake_pca.get_robust_pca = lambda *a, **kw: None

    return {
        "numpy": fake_np,
        "torch": fake_torch,
        "featlens.pca": fake_pca,
    }


class KMeansTests(unittest.TestCase):
    def _load_methods(self, mods):
        sys.modules.pop("featlens.methods", None)
        with mock.patch.dict(sys.modules, mods):
            return importlib.import_module("featlens.methods")

    def test_kmeans_handles_identical_patches(self):
        mods = _make_fake_modules()
        methods_mod = self._load_methods(mods)
        # 2x2 grid of identical 3-D feature vectors with k=3 -> d2 is all zeros.
        fmap = _FakeTensor([
            [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        ])
        with mock.patch.dict(sys.modules, mods):
            labels = methods_mod.kmeans_labels(fmap, k=3)
        self.assertEqual(len(labels), 2)
        self.assertEqual(len(labels[0]), 2)

    def test_kmeans_distinct_patches_clusters_normally(self):
        mods = _make_fake_modules()
        methods_mod = self._load_methods(mods)
        fmap = _FakeTensor([
            [[0.0, 0.0], [0.1, 0.0]],
            [[10.0, 10.0], [10.1, 10.0]],
        ])
        with mock.patch.dict(sys.modules, mods):
            labels = methods_mod.kmeans_labels(fmap, k=2)
        self.assertEqual(labels[0][0], labels[0][1])
        self.assertEqual(labels[1][0], labels[1][1])
        self.assertNotEqual(labels[0][0], labels[1][0])


if __name__ == "__main__":
    unittest.main()
