import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


def _make_fake_modules(image_open=None, subplots=None, close_fn=None):
    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda x: x
    fake_np.clip = lambda x, lo, hi: x
    fake_np.stack = lambda xs: xs

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.dtype = object
    fake_torch.device = lambda d: d
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    fake_nn = types.ModuleType("torch.nn")
    fake_nn_f = types.ModuleType("torch.nn.functional")
    fake_nn.functional = fake_nn_f
    fake_torch.nn = fake_nn

    fake_einops = types.ModuleType("einops")
    fake_einops.rearrange = lambda x, *a, **kw: x

    fake_methods = types.ModuleType("featlens.methods")
    fake_methods.METHODS = ("pca", "cosine", "saliency", "kmeans", "foreground")

    fake_cache = types.ModuleType("featlens.cache")
    fake_cache.FeatureCache = object
    fake_cache.make_key = lambda *a, **kw: "k"

    fake_extractor = types.ModuleType("featlens.extractor")
    fake_extractor.FeatureExtractor = object
    fake_extractor.resolve_dtype = lambda d: d

    fake_pca = types.ModuleType("featlens.pca")
    fake_pca.fit_pca_stats = lambda *a, **kw: None
    fake_pca.get_pca_map = lambda *a, **kw: _FakeTile()

    fake_pil = types.ModuleType("PIL")
    fake_image = types.ModuleType("PIL.Image")
    fake_image.open = image_open or (lambda p: _FakeImage())
    fake_pil.Image = fake_image

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda backend: None
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = subplots
    fake_plt.close = close_fn
    fake_mpl.pyplot = fake_plt

    return {
        "numpy": fake_np,
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_nn_f,
        "einops": fake_einops,
        "featlens.methods": fake_methods,
        "featlens.cache": fake_cache,
        "featlens.extractor": fake_extractor,
        "featlens.pca": fake_pca,
        "PIL": fake_pil,
        "PIL.Image": fake_image,
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_plt,
    }


class _FakeTile:
    shape = (4, 4, 3)


class _FakeAx:
    def imshow(self, data):
        pass

    def set_xticks(self, vals):
        pass

    def set_yticks(self, vals):
        pass

    def set_title(self, title, fontsize=11):
        pass

    def set_ylabel(self, label, fontsize=11):
        pass


class _FakeAxes:
    def __init__(self, ax):
        self._ax = ax

    def __getitem__(self, idx):
        return [self._ax]

    def ravel(self):
        return [self._ax]


class _FakeFig:
    def __init__(self, save_exc=None, tight_exc=None):
        self.save_exc = save_exc
        self.tight_exc = tight_exc

    def tight_layout(self):
        if self.tight_exc is not None:
            raise self.tight_exc

    def savefig(self, *args, **kwargs):
        if self.save_exc is not None:
            raise self.save_exc


class _FakeImage:
    def __init__(self, tracker=None):
        self.tracker = tracker if tracker is not None else []
        self.exited = False

    def __enter__(self):
        self.tracker.append(("enter", self))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        self.tracker.append(("exit", self))
        return False

    def convert(self, mode):
        return f"converted:{mode}"


class _StopAfterOpen(RuntimeError):
    pass


class GridCleanupTests(unittest.TestCase):
    def _load_grid(self, modules):
        sys.modules.pop("featlens.grid", None)
        return importlib.import_module("featlens.grid")

    def _make_grid_instance(self, grid_mod, method="pca"):
        g = object.__new__(grid_mod.FeatureGrid)
        g.method = method
        g.basis = "per_tile"
        g.colormap = "turbo"
        g.k = 6
        g._cache = None
        g._models = []
        g.layers = [-1]
        return g

    def test_render_closes_opened_pil_images(self):
        tracker = []
        opened = []

        def fake_open(path):
            im = _FakeImage(tracker)
            opened.append(im)
            return im

        mods = _make_fake_modules(image_open=fake_open)
        with mock.patch.dict(sys.modules, mods):
            grid_mod = self._load_grid(mods)
            g = self._make_grid_instance(grid_mod)
            g._compose = mock.Mock(side_effect=_StopAfterOpen("stop"))
            with self.assertRaises(_StopAfterOpen):
                g.render(["a.png", "b.png"])

        self.assertEqual(len(opened), 2)
        self.assertTrue(
            all(im.exited for im in opened),
            f"Unclosed images: {[im.exited for im in opened]}",
        )

    def test_compose_closes_fig_once_on_savefig_error(self):
        fig = _FakeFig(save_exc=OSError("disk full"))
        ax = _FakeAx()
        closed = []
        mods = _make_fake_modules(
            subplots=lambda *a, **kw: (fig, _FakeAxes(ax)),
            close_fn=closed.append,
        )
        with mock.patch.dict(sys.modules, mods):
            grid_mod = self._load_grid(mods)
            g = self._make_grid_instance(grid_mod)
            with self.assertRaises(OSError):
                g._compose([[_FakeTile()]], ["m"], ["-1"], Path("out.png"), 2.0)

        self.assertEqual(closed, [fig])

    def test_compose_closes_fig_once_on_tight_layout_error(self):
        fig = _FakeFig(tight_exc=RuntimeError("layout failed"))
        ax = _FakeAx()
        closed = []
        mods = _make_fake_modules(
            subplots=lambda *a, **kw: (fig, _FakeAxes(ax)),
            close_fn=closed.append,
        )
        with mock.patch.dict(sys.modules, mods):
            grid_mod = self._load_grid(mods)
            g = self._make_grid_instance(grid_mod)
            with self.assertRaises(RuntimeError):
                g._compose([[_FakeTile()]], ["m"], ["-1"], None, 2.0)

        self.assertEqual(closed, [fig])

    def test_compose_happy_path_save_and_return_fig(self):
        fig = _FakeFig()
        ax = _FakeAx()
        closed = []
        mods = _make_fake_modules(
            subplots=lambda *a, **kw: (fig, _FakeAxes(ax)),
            close_fn=closed.append,
        )
        with mock.patch.dict(sys.modules, mods):
            grid_mod = self._load_grid(mods)
            g = self._make_grid_instance(grid_mod)
            out_dir = Path("tmp_out")
            with mock.patch.object(Path, "mkdir"):
                res_path = g._compose([[_FakeTile()]], ["m"], ["-1"], out_dir / "g.png", 2.0)
            self.assertEqual(res_path, str(out_dir / "g.png"))
            self.assertEqual(closed, [fig])

            closed.clear()
            fig2 = _FakeFig()
            mods["matplotlib.pyplot"].subplots = lambda *a, **kw: (fig2, _FakeAxes(ax))
            res_fig = g._compose([[_FakeTile()]], ["m"], ["-1"], None, 2.0)
            self.assertIs(res_fig, fig2)
            self.assertEqual(closed, [])


if __name__ == "__main__":
    unittest.main()
