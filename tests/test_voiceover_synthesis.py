"""Regression tests for empty audio handling and cache cleanup in video/voiceover.py."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "video" / "voiceover.py"


def _load_module(pipe_iter, write_side_effect=None):
    numpy_mod = types.ModuleType("numpy")
    numpy_mod.asarray = lambda x: list(x)

    def _concat(chunks):
        if not chunks:
            raise ValueError("need at least one array to concatenate")
        out = []
        for c in chunks:
            out.extend(c)
        return out

    numpy_mod.concatenate = _concat

    sf_mod = types.ModuleType("soundfile")

    def _write(path, data, sr):
        Path(path).write_bytes(b"RIFF")
        if write_side_effect is not None:
            write_side_effect(path)

    sf_mod.write = _write
    sf_mod.info = lambda path: types.SimpleNamespace(duration=1.0)

    manim_mod = types.ModuleType("manim")
    manim_mod.Scene = object

    stubs = {"numpy": numpy_mod, "soundfile": sf_mod, "manim": manim_mod}
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("video_voiceover", MOD_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._pipe = lambda: (lambda text, voice=None: pipe_iter)
        return mod


class TestVoiceoverSynthesis(unittest.TestCase):
    def test_rejects_empty_tts_output(self):
        mod = _load_module([])
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with mock.patch.object(mod, "CACHE", cache):
                with self.assertRaisesRegex(ValueError, "no audio"):
                    mod.synthesize("   ")
            self.assertEqual(list(cache.iterdir()), [])

    def test_cleans_up_partial_wav_if_meta_write_fails(self):
        chunk = types.SimpleNamespace(audio=[0.0, 0.1], tokens=[])
        mod = _load_module([chunk])
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with mock.patch.object(mod, "CACHE", cache):
                with mock.patch.object(
                    Path, "write_text", side_effect=OSError("disk full")
                ):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        mod.synthesize("Hello world.")
            self.assertEqual(list(cache.iterdir()), [], "Partial wav leaked in voiceover cache")


if __name__ == "__main__":
    unittest.main()
