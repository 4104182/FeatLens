"""Regression tests for img_size validation in featlens.adapters.load_spec."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "adapters" / "__init__.py"


def _load_module():
    featlens_pkg = types.ModuleType("featlens")
    featlens_pkg.__path__ = [str(MOD_PATH.parent.parent)]

    registry_mod = types.ModuleType("featlens.registry")
    registry_mod.resolve_spec = lambda spec: ("timm", spec)

    base_mod = types.ModuleType("featlens.adapters.base")
    base_mod.LoadedModel = object
    base_mod.infer_patch_size = lambda m: 16
    base_mod.real_index = lambda i, n: i

    def _make_adapter(name):
        m = types.ModuleType(f"featlens.adapters.{name}")
        m.load = lambda ident, img_size=224, pretrained=True, **kw: (name, ident, img_size)
        return m

    stubs = {
        "featlens": featlens_pkg,
        "featlens.registry": registry_mod,
        "featlens.adapters.base": base_mod,
        "featlens.adapters.custom_adapter": _make_adapter("custom_adapter"),
        "featlens.adapters.external_adapter": _make_adapter("external_adapter"),
        "featlens.adapters.hf_adapter": _make_adapter("hf_adapter"),
        "featlens.adapters.timm_adapter": _make_adapter("timm_adapter"),
        "featlens.adapters.torchhub_adapter": _make_adapter("torchhub_adapter"),
    }

    spec = importlib.util.spec_from_file_location(
        "featlens.adapters", MOD_PATH, submodule_search_locations=[str(MOD_PATH.parent)]
    )
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {**stubs, spec.name: mod}):
        spec.loader.exec_module(mod)
        return mod


class TestLoadSpecValidation(unittest.TestCase):
    def test_accepts_positive_img_size(self):
        mod = _load_module()
        self.assertEqual(
            mod.load_spec("dino_vitb16", img_size=224), ("timm_adapter", "dino_vitb16", 224)
        )

    def test_rejects_non_positive_or_bool_img_size(self):
        mod = _load_module()
        for bad in (0, -224, True, False, 224.5):
            with self.assertRaisesRegex(ValueError, "img_size"):
                mod.load_spec("dino_vitb16", img_size=bad)


if __name__ == "__main__":
    unittest.main()
