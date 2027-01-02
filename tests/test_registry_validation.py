"""Regression tests for empty/malformed model spec validation in featlens/registry.py."""

import importlib.util
import unittest
from pathlib import Path

MOD_PATH = Path(__file__).resolve().parent.parent / "featlens" / "registry.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("featlens.registry", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestResolveSpecValidation(unittest.TestCase):
    def test_accepts_valid_specs(self):
        mod = _load_module()
        self.assertEqual(
            mod.resolve_spec("dinov2_vitb14"), ("timm", "vit_base_patch14_dinov2.lvd142m")
        )
        self.assertEqual(mod.resolve_spec("vjepa2_1_vitb16"), ("hub", "vjepa2_1_vitb16"))
        self.assertEqual(mod.resolve_spec("hf:facebook/dinov2-base"), ("hf", "facebook/dinov2-base"))
        self.assertEqual(
            mod.resolve_spec("timm:vit_base_patch16_224"), ("timm", "vit_base_patch16_224")
        )

    def test_rejects_empty_or_whitespace_spec(self):
        mod = _load_module()
        for bad in ("", "   ", None):
            with self.assertRaisesRegex(ValueError, "non-empty string"):
                mod.resolve_spec(bad)

    def test_rejects_backend_prefix_without_identifier(self):
        mod = _load_module()
        for bad in ("timm:", "hf:   ", "hub:", "custom:", "external:"):
            with self.assertRaisesRegex(ValueError, "missing an identifier"):
                mod.resolve_spec(bad)


if __name__ == "__main__":
    unittest.main()
