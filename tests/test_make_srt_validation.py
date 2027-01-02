"""Regression tests for scene path traversal and duration validation in video/make_srt.py."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "video" / "make_srt.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("video_make_srt", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMakeSrtValidation(unittest.TestCase):
    def test_rejects_scene_path_traversal(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "captions"
            log_dir.mkdir()
            secret = tmp_path / "secret.json"
            secret.write_text(json.dumps([[0.0, 1.0, "secret"]]), encoding="utf-8")
            out = tmp_path / "out.srt"
            with mock.patch.object(mod, "LOG", log_dir):
                with mock.patch.object(sys, "argv", ["make_srt.py", str(out), "../secret:1.0"]):
                    with self.assertRaisesRegex(ValueError, "Invalid scene name"):
                        mod.main()

    def test_rejects_non_finite_or_negative_duration(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "captions"
            log_dir.mkdir()
            (log_dir / "Scene1.json").write_text(
                json.dumps([[0.0, 1.0, "hello"]]), encoding="utf-8"
            )
            out = tmp_path / "out.srt"
            with mock.patch.object(mod, "LOG", log_dir):
                for bad_dur in ("nan", "inf", "-1.0"):
                    with mock.patch.object(
                        sys, "argv", ["make_srt.py", str(out), f"Scene1:{bad_dur}"]
                    ):
                        with self.assertRaisesRegex(ValueError, "duration"):
                            mod.main()

    def test_writes_valid_srt(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "captions"
            log_dir.mkdir()
            (log_dir / "Scene1.json").write_text(
                json.dumps([[0.0, 1.5, "hello world"]]), encoding="utf-8"
            )
            out = tmp_path / "out.srt"
            with mock.patch.object(mod, "LOG", log_dir):
                with mock.patch.object(sys, "argv", ["make_srt.py", str(out), "Scene1:2.0"]):
                    mod.main()
            text = out.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:01,500", text)
            self.assertIn("hello world", text)


if __name__ == "__main__":
    unittest.main()
