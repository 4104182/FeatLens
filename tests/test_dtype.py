"""Mixed-precision extraction: ``dtype=`` on FeatureExtractor / FeatureGrid (CPU, no downloads)."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from featlens import FeatureExtractor, FeatureGrid
from featlens.adapters import custom_adapter
from featlens.cache import make_key
from featlens.extractor import resolve_dtype

IMAGE = "examples/images/cat.jpg"
SIZE = 32  # input pixels; a stride-8 conv gives a 4 x 4 feature grid


def _extractor(dtype="float32", seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=8, stride=8), nn.GELU(), nn.Conv2d(32, 16, 1)
    )
    lm = custom_adapter.load(model, patch_size=8, feature_fn=lambda m, x: m(x), name="tiny")
    return FeatureExtractor(lm, img_size=SIZE, dtype=dtype)


def _features(dtype):
    ex = _extractor(dtype)
    images = ex.load_images([IMAGE])
    return ex(images)  # [1, 1, D, 4, 4]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_low_precision_features_are_float32_and_close_to_full_precision(dtype):
    ref = _features("float32")
    low = _features(dtype)
    assert low.dtype == torch.float32  # visualization math always runs in float32
    assert low.shape == ref.shape
    # Per-patch feature vectors point the same way, which is what PCA / cosine colors depend on.
    cos = F.cosine_similarity(low.flatten(2), ref.flatten(2), dim=2)
    assert cos.min() > 0.99


def test_low_precision_actually_runs_under_autocast():
    seen = []

    def feature_fn(m, x):
        out = m(x)
        seen.append(out.dtype)
        return out

    lm = custom_adapter.load(nn.Conv2d(3, 8, 8, stride=8), patch_size=8, feature_fn=feature_fn)
    ex = FeatureExtractor(lm, img_size=SIZE, dtype="bfloat16")
    ex(ex.load_images([IMAGE]))
    assert seen == [torch.bfloat16]


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, torch.float32),
        ("float32", torch.float32),
        ("bf16", torch.bfloat16),
        ("FLOAT16", torch.float16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_resolve_dtype_accepts_names_aliases_and_torch_dtypes(value, expected):
    assert resolve_dtype(value) == expected


@pytest.mark.parametrize("bad", ["float64", "int8", torch.float64])
def test_unknown_dtype_lists_the_options(bad):
    with pytest.raises(ValueError, match="bfloat16"):
        resolve_dtype(bad)


def test_grid_renders_with_bfloat16():
    grid = FeatureGrid(
        [("tiny", _extractor().lm)],
        layers=[0],
        img_size=SIZE,
        interpolation_size=SIZE,
        device="cpu",
        dtype="bfloat16",
    )
    assert grid._models[0][1].dtype == torch.bfloat16
    data = grid.render(IMAGE, return_data=True)
    assert data["tiles"].shape == (1, 1, SIZE, SIZE, 3)


def test_cache_key_separates_precisions_but_keeps_float32_keys():
    args = (b"img", "tiny", SIZE, "squash", [0], True)
    # The float32 key is unchanged from before dtype existed, so existing caches stay valid.
    assert make_key(*args) == make_key(*args, dtype="float32")
    assert make_key(*args, dtype="bfloat16") != make_key(*args)
    assert make_key(*args, dtype="bfloat16") != make_key(*args, dtype="float16")
