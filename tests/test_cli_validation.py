"""Regression tests for FeatLens CLI config loading and numeric argument validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from featlens import cli


class TestCliValidation(unittest.TestCase):
    def test_load_config_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "real.yaml"
            target.write_text("models:\n  - dino_vitb16\n", encoding="utf-8")
            link = root / "link.yaml"
            link.symlink_to(target)
            with self.assertRaises(OSError):
                cli._load_config(str(link))

    def test_load_config_rejects_non_mapping_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "list.yaml"
            cfg.write_text("- not-a-mapping\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cli._load_config(str(cfg))

    def test_load_config_reads_regular_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "ok.yaml"
            cfg.write_text("models:\n  - vit_tiny_patch16_224\n", encoding="utf-8")
            self.assertEqual(cli._load_config(str(cfg)), {"models": ["vit_tiny_patch16_224"]})

    def test_main_rejects_invalid_numeric_flags(self) -> None:
        bad_cases = [
            ["--models", "m", "--images", "a.png", "--overlay-alpha", "nan"],
            ["--models", "m", "--images", "a.png", "--overlay-alpha", "1.5"],
            ["--models", "m", "--images", "a.png", "--seed", "inf", "0.5"],
            ["--models", "m", "--images", "a.png", "--k", "0"],
            ["--models", "m", "--images", "a.png", "--n-frames", "0"],
            ["--models", "m", "--images", "a.png", "--img-size", "0"],
            ["--models", "m", "--images", "a.png", "--topk", "0"],
        ]
        for argv in bad_cases:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(argv)
                self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
