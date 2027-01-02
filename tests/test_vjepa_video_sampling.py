"""Regression tests for sampled_frames validation and cleanup in examples/vjepa_video.py."""

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent.parent / "examples" / "vjepa_video.py"


class _FakeImageHandle:
    def __init__(self, frame):
        self.frame = frame
        self.closed = False
        self.converted = ("RGB", frame)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def convert(self, mode):
        return (mode, self.frame)


class _FakeIndexArray:
    def __init__(self, vals):
        self.vals = vals

    def round(self):
        return self

    def astype(self, _):
        return [int(round(v)) for v in self.vals]


def _load_sampled_frames(frames):
    handles = []

    image_mod = types.ModuleType("PIL.Image")

    def _fromarray(f):
        h = _FakeImageHandle(f)
        handles.append(h)
        return h

    image_mod.fromarray = _fromarray

    np_mod = types.ModuleType("numpy")

    def _linspace(start, stop, num):
        if num <= 0:
            return _FakeIndexArray([])
        if num == 1:
            return _FakeIndexArray([start])
        step = (stop - start) / (num - 1)
        return _FakeIndexArray([start + i * step for i in range(num)])

    np_mod.linspace = _linspace

    iio_v3_mod = types.ModuleType("imageio.v3")
    iio_v3_mod.imiter = lambda path: iter(frames)
    iio_pkg = types.ModuleType("imageio")
    iio_pkg.v3 = iio_v3_mod

    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"), filename=str(MOD_PATH))
    func_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sampled_frames"
    )
    mod_ast = ast.Module(body=[func_node], type_ignores=[])
    ns = {"Image": image_mod, "np": np_mod}
    exec(compile(mod_ast, str(MOD_PATH), "exec"), ns)
    stubs = {"imageio": iio_pkg, "imageio.v3": iio_v3_mod}
    return ns["sampled_frames"], handles, stubs


class TestVjepaSampledFrames(unittest.TestCase):
    def test_rejects_empty_clip(self):
        sampled_frames, _handles, stubs = _load_sampled_frames([])
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "No frames decoded"):
                sampled_frames("empty.mp4", 4)

    def test_rejects_non_positive_n(self):
        sampled_frames, _handles, stubs = _load_sampled_frames(["f0", "f1"])
        with mock.patch.dict(sys.modules, stubs):
            with self.assertRaisesRegex(ValueError, "positive"):
                sampled_frames("clip.mp4", 0)

    def test_closes_intermediate_pil_handles(self):
        sampled_frames, handles, stubs = _load_sampled_frames(["f0", "f1", "f2"])
        with mock.patch.dict(sys.modules, stubs):
            out = sampled_frames("clip.mp4", 2)
        self.assertEqual(out, [("RGB", "f0"), ("RGB", "f2")])
        self.assertEqual(len(handles), 3)
        self.assertTrue(all(h.closed for h in handles), "Intermediate PIL handles were not closed")


if __name__ == "__main__":
    unittest.main()
