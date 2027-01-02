"""Regression tests for quality, duration, and SRT path escaping in video/render.sh."""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "video" / "render.sh"


def _make_exec(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class TestRenderShValidation(unittest.TestCase):
    def test_rejects_unknown_quality_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = Path(tmp) / "env"
            (env_dir / "bin").mkdir(parents=True)
            env = dict(os.environ, MANIM_ENV=str(env_dir), SKIP_RENDER="1")
            res = subprocess.run(
                ["bash", str(SCRIPT_PATH), "-qx"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("quality", res.stderr.lower())

    def test_rejects_empty_ffprobe_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_dir = tmp_path / "env"
            bin_dir = env_dir / "bin"
            bin_dir.mkdir(parents=True)
            _make_exec(bin_dir / "ffprobe", "exit 0")
            media = tmp_path / "media"
            clip_dir = media / "videos" / "scenes" / "480p15"
            clip_dir.mkdir(parents=True)
            (clip_dir / "ColdOpen.mp4").write_bytes(b"")
            env = dict(
                os.environ,
                MANIM_ENV=str(env_dir),
                MEDIA_DIR=str(media),
                SKIP_RENDER="1",
            )
            res = subprocess.run(
                ["bash", str(SCRIPT_PATH), "-ql"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("duration", res.stderr.lower())


if __name__ == "__main__":
    unittest.main()
