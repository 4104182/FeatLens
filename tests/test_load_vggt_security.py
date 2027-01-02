import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "backbones" / "load_vggt.py"


class _FakeModel:
    def __init__(self):
        self.aggregator = types.SimpleNamespace(
            patch_embed=types.SimpleNamespace(blocks=list(range(24)), forward_features=lambda x: x)
        )

    def load_state_dict(self, state):
        pass

    def eval(self):
        return self


def _load_vggt():
    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = object
    fake_torch.nn = fake_nn
    fake_torch.load = mock.Mock(return_value={})

    fake_common = types.ModuleType("common")
    fake_common.cli = mock.Mock()
    fake_common.download = mock.Mock(return_value="/tmp/vggt_1b.pt")
    fake_common.norm2_hook = mock.Mock()
    fake_common.require_repo = mock.Mock(return_value="/tmp/fake_vggt")

    fake_external_adapter = types.ModuleType("featlens.adapters.external_adapter")

    def _fake_ext_load(repo_dir, build_fn, **kwargs):
        model = build_fn()
        return types.SimpleNamespace(model=model, num_blocks=kwargs["num_blocks"])

    fake_external_adapter.load = mock.Mock(side_effect=_fake_ext_load)

    fake_adapters = types.ModuleType("featlens.adapters")
    fake_adapters.external_adapter = fake_external_adapter

    fake_featlens = types.ModuleType("featlens")
    fake_featlens.__path__ = []
    fake_featlens.adapters = fake_adapters

    fake_vggt_mod = types.ModuleType("vggt.models.vggt")
    fake_vggt_mod.VGGT = _FakeModel
    fake_vggt_models = types.ModuleType("vggt.models")
    fake_vggt_models.vggt = fake_vggt_mod
    fake_vggt = types.ModuleType("vggt")
    fake_vggt.models = fake_vggt_models

    patched = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "common": fake_common,
        "featlens": fake_featlens,
        "featlens.adapters": fake_adapters,
        "featlens.adapters.external_adapter": fake_external_adapter,
        "vggt": fake_vggt,
        "vggt.models": fake_vggt_models,
        "vggt.models.vggt": fake_vggt_mod,
    }
    spec = importlib.util.spec_from_file_location("load_vggt_test_mod", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, patched):
        spec.loader.exec_module(mod)
    return mod, patched, fake_torch


class TestLoadVggtSecurity(unittest.TestCase):
    def test_torch_load_uses_weights_only_true(self):
        mod, patched, fake_torch = _load_vggt()
        with mock.patch.dict(sys.modules, patched):
            mod.load(repo_dir="/tmp/fake_vggt")
        fake_torch.load.assert_called_once_with(
            "/tmp/vggt_1b.pt", map_location="cpu", weights_only=True
        )


if __name__ == "__main__":
    unittest.main()
