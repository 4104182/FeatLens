import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeTensor:
    def detach(self):
        return self

    def cpu(self):
        return self


class _FakeEncoder:
    def __init__(self):
        self.embed_dim = 16
        self.blocks = [object()]
        self.loaded = None

    def load_state_dict(self, sd, strict=False):
        self.loaded = sd

    def eval(self):
        pass


def _make_fake_modules(torch_load_fn, hub_url_fn):
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.load = torch_load_fn
    fake_torch.hub = types.SimpleNamespace(
        load=lambda *a, **kw: _FakeEncoder(),
        load_state_dict_from_url=hub_url_fn,
    )

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = object
    fake_nn.Parameter = _FakeTensor
    fake_torch.nn = fake_nn

    fake_base = types.ModuleType("featlens.adapters.base")

    class _LoadedModel:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_base.LoadedModel = _LoadedModel
    fake_base.real_index = lambda idx, n: idx if idx >= 0 else n + idx

    return {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "featlens.adapters.base": fake_base,
    }


class TorchHubSecurityTests(unittest.TestCase):
    def _load_adapter(self, mods):
        sys.modules.pop("featlens.adapters.torchhub_adapter", None)
        with mock.patch.dict(sys.modules, mods):
            return importlib.import_module("featlens.adapters.torchhub_adapter")

    def test_ckpt_path_rejects_symlink(self):
        load_calls = []

        def fake_load(target, **kw):
            load_calls.append((target, kw))
            return {"w": _FakeTensor()}

        mods = _make_fake_modules(fake_load, lambda *a, **kw: {"w": _FakeTensor()})
        adapter = self._load_adapter(mods)

        with tempfile.TemporaryDirectory() as d:
            real_file = Path(d) / "real.pt"
            real_file.write_bytes(b"ckpt")
            link = Path(d) / "link.pt"
            os.symlink(real_file, link)

            with mock.patch.dict(sys.modules, mods):
                with self.assertRaises(OSError):
                    adapter.load("vjepa2_vitl16", ckpt_path=str(link))

        self.assertEqual(load_calls, [])

    def test_ckpt_path_uses_weights_only_and_file_object(self):
        load_calls = []

        def fake_load(target, **kw):
            load_calls.append((target, kw))
            return {"w": _FakeTensor()}

        mods = _make_fake_modules(fake_load, lambda *a, **kw: {"w": _FakeTensor()})
        adapter = self._load_adapter(mods)

        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "model.pt"
            ckpt.write_bytes(b"ckpt")

            with mock.patch.dict(sys.modules, mods):
                adapter.load("vjepa2_vitl16", ckpt_path=str(ckpt))

        self.assertEqual(len(load_calls), 1)
        target, kw = load_calls[0]
        self.assertTrue(hasattr(target, "read"), f"expected open file object, got {type(target)}")
        self.assertIs(kw.get("weights_only"), True)
        self.assertEqual(kw.get("map_location"), "cpu")

    def test_pretrained_url_uses_weights_only(self):
        url_calls = []

        def fake_url(url, **kw):
            url_calls.append((url, kw))
            return {"w": _FakeTensor()}

        mods = _make_fake_modules(lambda *a, **kw: {"w": _FakeTensor()}, fake_url)
        adapter = self._load_adapter(mods)

        with mock.patch.dict(sys.modules, mods):
            adapter.load("vjepa2_vitl16", pretrained=True)

        self.assertEqual(len(url_calls), 1)
        _url, kw = url_calls[0]
        self.assertIs(kw.get("weights_only"), True)
        self.assertEqual(kw.get("map_location"), "cpu")


if __name__ == "__main__":
    unittest.main()
