import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "quickstart.py"


def _load_compare_models(namespace):
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))
    func_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_compare_models"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(MODULE_PATH), "exec"), namespace)
    return namespace["_compare_models"]


class _FakeAxes:
    def ravel(self):
        return [mock.Mock(), mock.Mock(), mock.Mock()]


class TestQuickstartCompareModelsCleanup(unittest.TestCase):
    def test_closes_fig_on_savefig_error(self):
        fake_fig = mock.Mock()
        fake_fig.savefig.side_effect = RuntimeError("disk full")

        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = mock.Mock(return_value=(fake_fig, _FakeAxes()))
        fake_plt.close = mock.Mock()

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.pyplot = fake_plt

        fake_tensor = mock.Mock()
        fake_tensor.permute.return_value = fake_tensor

        class _FakeFeats:
            def __getitem__(self, idx):
                return fake_tensor

        class _FakeExtractor:
            def __init__(self, spec, layers=None, img_size=None):
                pass

            def load_images(self, paths):
                return paths

            def forward(self, imgs):
                return _FakeFeats()

        fake_methods = types.SimpleNamespace(colorize=mock.Mock(return_value="rgb"))
        fake_featlens = types.ModuleType("featlens")
        fake_featlens.FeatureExtractor = _FakeExtractor
        fake_featlens.methods = fake_methods

        ns = {"IMAGES": Path("/tmp"), "HERE": Path("/tmp")}
        fn = _load_compare_models(ns)
        patched = {
            "matplotlib": fake_mpl,
            "matplotlib.pyplot": fake_plt,
            "featlens": fake_featlens,
        }
        with mock.patch.dict(sys.modules, patched):
            with self.assertRaises(RuntimeError):
                fn()

        fake_plt.close.assert_called_once_with(fake_fig)


if __name__ == "__main__":
    unittest.main()
