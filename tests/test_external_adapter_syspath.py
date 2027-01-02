"""Regression tests for sys.path rollback on failure in external_adapter.load."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "external_adapter.py"


def _load_module(custom_load_side_effect=None):
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")

    class _Module:
        pass

    nn_mod.Module = _Module
    torch_mod.nn = nn_mod

    featlens_pkg = types.ModuleType("featlens")
    featlens_pkg.__path__ = [str(MOD_PATH.parent.parent)]
    adapters_pkg = types.ModuleType("featlens.adapters")
    adapters_pkg.__path__ = [str(MOD_PATH.parent)]

    preprocess_mod = types.ModuleType("featlens.preprocess")
    preprocess_mod.IMAGENET_MEAN = (0.485, 0.456, 0.406)
    preprocess_mod.IMAGENET_STD = (0.229, 0.224, 0.225)

    custom_mod = types.ModuleType("featlens.adapters.custom_adapter")
    if custom_load_side_effect is None:
        custom_mod.load = lambda model, **kwargs: model
    else:
        custom_mod.load = custom_load_side_effect

    base_mod = types.ModuleType("featlens.adapters.base")
    base_mod.LoadedModel = object

    stubs = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "featlens": featlens_pkg,
        "featlens.adapters": adapters_pkg,
        "featlens.preprocess": preprocess_mod,
        "featlens.adapters.custom_adapter": custom_mod,
        "featlens.adapters.base": base_mod,
    }

    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("featlens.adapters.external_adapter", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, _Module


class TestExternalAdapterSysPathRollback(unittest.TestCase):
    def test_removes_repo_dir_from_sys_path_when_builder_raises(self):
        mod, _Module = _load_module()
        with tempfile.TemporaryDirectory() as repo_dir:
            orig_path = list(sys.path)
            self.assertNotIn(repo_dir, sys.path)

            def boom():
                raise RuntimeError("builder failed")

            with self.assertRaisesRegex(RuntimeError, "builder failed"):
                mod.load(repo_dir, boom, hook_target="blocks", patch_size=14)
            self.assertNotIn(repo_dir, sys.path, "repo_dir leaked into sys.path after builder() error")
            self.assertEqual(sys.path, orig_path)

    def test_removes_repo_dir_from_sys_path_when_builder_returns_non_module(self):
        mod, _Module = _load_module()
        with tempfile.TemporaryDirectory() as repo_dir:
            orig_path = list(sys.path)
            with self.assertRaisesRegex(TypeError, "must return an nn.Module"):
                mod.load(repo_dir, lambda: object(), hook_target="blocks", patch_size=14)
            self.assertNotIn(repo_dir, sys.path, "repo_dir leaked into sys.path after TypeError")
            self.assertEqual(sys.path, orig_path)

    def test_keeps_preexisting_repo_dir_on_failure(self):
        mod, _Module = _load_module()
        with tempfile.TemporaryDirectory() as repo_dir:
            sys.path.append(repo_dir)
            try:
                with self.assertRaisesRegex(RuntimeError, "builder failed"):
                    mod.load(
                        repo_dir,
                        lambda: (_ for _ in ()).throw(RuntimeError("builder failed")),
                        hook_target="blocks",
                        patch_size=14,
                    )
                self.assertIn(repo_dir, sys.path, "Pre-existing repo_dir should not be removed")
            finally:
                if repo_dir in sys.path:
                    sys.path.remove(repo_dir)

    def test_removes_repo_dir_when_custom_adapter_load_raises(self):
        def bad_load(*args, **kwargs):
            raise ValueError("bad hook target")

        mod, Module = _load_module(custom_load_side_effect=bad_load)
        with tempfile.TemporaryDirectory() as repo_dir:
            orig_path = list(sys.path)
            with self.assertRaisesRegex(ValueError, "bad hook target"):
                mod.load(repo_dir, lambda: Module(), hook_target="missing", patch_size=14)
            self.assertNotIn(
                repo_dir, sys.path, "repo_dir leaked into sys.path after custom_adapter.load() error"
            )
            self.assertEqual(sys.path, orig_path)


if __name__ == "__main__":
    unittest.main()
