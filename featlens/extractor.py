"""FeatureExtractor: load any model and pull dense feature maps from any layer.

``forward(images) -> [B, L, D, H_feat, W_feat]`` — a stack of per-layer dense maps. This is
the single contract the visualization layer consumes. Derived from the proven
``FrozenBackbone`` access pattern, generalized across backends via the adapter layer.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn

from .adapters import LoadedModel, load_spec, real_index
from .preprocess import build_transform, denormalize
from .tokens import tokens_to_grid

DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    """Map ``"float32"`` / ``"bfloat16"`` / ``"float16"`` (or a ``torch.dtype``) to a dtype."""
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        if dtype in DTYPES.values():
            return dtype
    elif str(dtype).lower() in DTYPES:
        return DTYPES[str(dtype).lower()]
    raise ValueError(f"dtype must be one of 'float32', 'bfloat16', 'float16' (got {dtype!r}).")


class FeatureExtractor(nn.Module):
    def __init__(
        self,
        model: str | LoadedModel,
        layers: Sequence[int] | None = None,
        img_size: int = 224,
        pretrained: bool = True,
        frozen: bool = True,
        resize_mode: str = "squash",
        dtype: str | torch.dtype = "float32",
        **load_kwargs,
    ):
        """``dtype`` sets the precision of the forward pass: ``"float32"`` (default), or
        ``"bfloat16"`` / ``"float16"`` to run under :func:`torch.autocast` and save memory on large
        backbones. Weights stay in float32, and the returned features are always float32.
        """
        super().__init__()
        self.dtype = resolve_dtype(dtype)
        if isinstance(model, LoadedModel):
            self.lm = model
        elif isinstance(model, str):
            self.lm = load_spec(model, img_size=img_size, pretrained=pretrained, **load_kwargs)
        else:
            raise TypeError(
                "Pass a model spec string or a LoadedModel. For a raw nn.Module use "
                "featlens.adapters.custom_adapter.load(...) / external_adapter.load(...)."
            )

        self.model = self.lm.model
        self.name = self.lm.name
        self.img_size = int(img_size)
        self.resize_mode = resize_mode
        self.patch_size = int(self.lm.patch_size)
        self.mean, self.std = self.lm.mean, self.lm.std

        if self.lm.mode == "callable":
            # A feature_fn yields a single feature map; it's one "layer".
            self.layers = [0]
        else:
            self.layers = [int(x) for x in (layers if layers is not None else [-1])]
            for idx in self.layers:
                real_index(idx, self.lm.num_blocks)  # validate range (allows negatives)

        self._features = {}
        self._hook_handles = []
        if self.lm.mode == "hook":
            self._register_hooks()

        if frozen:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    # ---- transforms / IO -------------------------------------------------
    @property
    def transform(self):
        return build_transform(self.img_size, self.mean, self.std, self.resize_mode)

    def load_images(self, paths: Sequence[str | Path]) -> torch.Tensor:
        from PIL import Image

        tf = self.transform
        tensors = []
        for p in paths:
            with Image.open(p) as im:
                tensors.append(tf(im.convert("RGB")))
        return torch.stack(tensors, dim=0)

    def denormalize(self, image: torch.Tensor):
        return denormalize(image, self.mean, self.std)

    # ---- hooks -----------------------------------------------------------
    def _register_hooks(self):
        try:
            for idx in self.layers:
                module = self.lm.hook_module_fn(self.model, idx)
                self._hook_handles.append(module.register_forward_hook(self._make_hook(idx)))
        except BaseException:
            self.remove_hooks()
            raise

    def _make_hook(self, layer_idx: int):
        store = self._features

        def hook(_module, _inp, output):
            tensor = output
            if isinstance(output, (tuple, list)):
                tensor = next((o for o in output if torch.is_tensor(o)), None)
            if not torch.is_tensor(tensor):
                raise RuntimeError(f"Hook at layer {layer_idx} got non-tensor output.")
            store[layer_idx] = tensor.detach()

        return hook

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    # ---- forward ---------------------------------------------------------
    def autocast(self, device_type: str):
        """Autocast context for the forward pass (a no-op for float32)."""
        if self.dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device_type, dtype=self.dtype)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        if H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(
                f"Input size {(H, W)} must be divisible by patch_size={self.patch_size}."
            )
        h_feat, w_feat = H // self.patch_size, W // self.patch_size

        if self.lm.mode == "callable":
            maps = [self._extract_callable(images, h_feat, w_feat)]
        elif self.lm.mode == "hidden_states":
            maps = self._extract_hidden_states(images, h_feat, w_feat)
        else:
            maps = self._extract_via_hooks(images, h_feat, w_feat)

        # Hooks capture tokens in the autocast dtype; visualization math stays in float32.
        return torch.stack(maps, dim=1).float()  # [B, L, D, h, w]

    def _run_model(self, images: torch.Tensor, **kwargs):
        inp = images.unsqueeze(2) if self.lm.uses_temporal else images
        with torch.no_grad(), self.autocast(images.device.type):
            return self.model(inp, **kwargs)

    def extract_clip(self, clip: torch.Tensor, n_temporal: int) -> torch.Tensor:
        """Spatiotemporal extraction for a temporal model: ``[B,C,T,H,W] -> [B, L, T', D, h, w]``.

        Runs the clip through the hooked model (no single-frame unsqueeze) and splits each layer's
        token sequence into ``n_temporal`` per-time-step grids via
        :func:`featlens.tokens.tokens_to_spatiotemporal`. Used by :func:`featlens.video` for V-JEPA.
        """
        from .tokens import tokens_to_spatiotemporal

        if self.lm.mode != "hook":
            raise NotImplementedError("extract_clip requires a hook-mode (V-JEPA) model.")
        B, C, T, H, W = clip.shape
        h_feat, w_feat = H // self.patch_size, W // self.patch_size
        self._features.clear()
        prev = getattr(self.model, "out_layers", "__missing__")
        if prev != "__missing__":
            self.model.out_layers = None
        try:
            with torch.no_grad(), self.autocast(clip.device.type):
                self.model(clip)
        finally:
            if prev != "__missing__":
                self.model.out_layers = prev
        maps = []
        for idx in self.layers:
            if idx not in self._features:
                raise RuntimeError(f"No hooked feature captured for layer {idx}.")
            st = tokens_to_spatiotemporal(self._features[idx], B, n_temporal, h_feat, w_feat, idx)
            maps.append(st)  # [T', B, D, h, w]
        return (
            torch.stack(maps, dim=1).permute(2, 1, 0, 3, 4, 5).contiguous().float()
        )  # [B, L, T', D, h, w]

    def _extract_via_hooks(self, images, h_feat, w_feat) -> list[torch.Tensor]:
        self._features.clear()
        # V-JEPA 2.1 encoders expose an out_layers shortcut that conflicts with arbitrary
        # block hooks; disable it for the duration of the forward.
        prev = getattr(self.model, "out_layers", "__missing__")
        if prev != "__missing__":
            self.model.out_layers = None
        try:
            self._run_model(images)
        finally:
            if prev != "__missing__":
                self.model.out_layers = prev
        out = []
        for idx in self.layers:
            if idx not in self._features:
                raise RuntimeError(f"No hooked feature captured for layer {idx}.")
            grid, _ = tokens_to_grid(self._features[idx], images.shape[0], h_feat, w_feat, idx)
            out.append(grid)
        return out

    def _extract_hidden_states(self, images, h_feat, w_feat) -> list[torch.Tensor]:
        out = self._run_model(images, output_hidden_states=True)
        hs = out.hidden_states  # tuple len num_blocks+1
        result = []
        for idx in self.layers:
            real = real_index(idx, self.lm.num_blocks)
            tokens = hs[real + self.lm.hidden_states_offset]
            grid, _ = tokens_to_grid(tokens, images.shape[0], h_feat, w_feat, idx)
            result.append(grid)
        return result

    def _extract_callable(self, images, h_feat, w_feat) -> torch.Tensor:
        with torch.no_grad(), self.autocast(images.device.type):
            tokens = self.lm.feature_fn(self.model, images)
        grid, _ = tokens_to_grid(tokens, images.shape[0], h_feat, w_feat, 0)
        return grid
