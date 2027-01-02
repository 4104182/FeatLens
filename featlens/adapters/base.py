"""Adapter base types.

Every backend (timm / hf / torchhub / external / custom) resolves a model spec into a
``LoadedModel`` descriptor. The extractor then drives all of them uniformly via one of
three modes:

- ``"hook"``          : register forward hooks on per-block modules (ViTs, CNNs, V-JEPA).
- ``"hidden_states"`` : run once with ``output_hidden_states=True`` and read the tuple (HF).
- ``"callable"``      : call a user ``feature_fn(model, images)`` (the escape hatch).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch.nn as nn


@dataclass
class LoadedModel:
    model: nn.Module
    num_blocks: int
    embed_dim: int
    patch_size: int
    mean: Sequence[float]
    std: Sequence[float]
    mode: str  # "hook" | "hidden_states" | "callable"
    # mode="hook": maps (model, block_index) -> the submodule to hook.
    hook_module_fn: Callable[[nn.Module, int], nn.Module] | None = None
    # mode="callable": feature_fn(model, images) -> [B, N, D] or [B, D, h, w].
    feature_fn: Callable | None = None
    # mode="hidden_states": +1 offset so block index i -> hidden_states[i+1] (skip embeddings).
    hidden_states_offset: int = 1
    uses_temporal: bool = False  # V-JEPA 2.1 expects a time axis
    name: str = "model"
    extra: dict = field(default_factory=dict)


def _validate_square_patch_size(value) -> int:
    if isinstance(value, (tuple, list)):
        if len(value) != 2 or value[0] != value[1]:
            raise ValueError(f"Only square patch sizes are supported, got {value}.")
        size = int(value[0])
    else:
        size = int(value)
    if size <= 0:
        raise ValueError(f"Invalid patch size {size} (expected > 0).")
    return size


def infer_patch_size(model: nn.Module) -> int | None:
    """Infer a square ViT patch size from a model's patch_embed, if present."""
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is None:
        return None
    patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is not None:
        return _validate_square_patch_size(patch_size)
    proj = getattr(patch_embed, "proj", None)
    kernel_size = getattr(proj, "kernel_size", None)
    if kernel_size is not None:
        return _validate_square_patch_size(kernel_size)
    return None


def real_index(idx: int, num_blocks: int) -> int:
    """Resolve a possibly-negative block index against the block count."""
    r = idx if idx >= 0 else num_blocks + idx
    if not (0 <= r < num_blocks):
        raise ValueError(f"Layer index {idx} out of range for a model with {num_blocks} blocks.")
    return r
