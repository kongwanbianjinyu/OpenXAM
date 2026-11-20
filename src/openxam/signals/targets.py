"""How a future quantity is computed from future frames.

A target turns ``N`` frames, ``[N, 3, H, W]`` in [-1, 1], into ``[N, tokens_per_frame,
token_dim]`` real-valued tokens. It has nothing to train. A target built on a pretrained
encoder keeps it frozen and outside the module tree, so the encoder is neither optimized
nor written into checkpoints, and loads it when the first training batch arrives.

A new target is a class with ``token_dim``, ``tokens_per_frame`` and ``__call__(frames)``,
registered under a loss type with ``openxam.signals.register_target``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


class PixelPatchTarget:
    """The future frame itself at low resolution, as a grid of pixel patches.

    The cheapest target: no extra model. A frame is resized to ``grid * patch`` pixels on a
    side and cut into ``grid x grid`` patches of ``3 * patch * patch`` values.
    """

    def __init__(self, grid: int = 8, patch: int = 4):
        self.grid, self.patch = int(grid), int(patch)
        self.tokens_per_frame = self.grid**2
        self.token_dim = 3 * self.patch**2

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> Tensor:
        side = self.grid * self.patch
        small = F.interpolate(frames.float(), size=(side, side), mode="bilinear", align_corners=False, antialias=True)
        return F.unfold(small, kernel_size=self.patch, stride=self.patch).transpose(1, 2)


class VisionFeatureTarget:
    """Patch features of the future frame from a frozen pretrained vision encoder.

    ``encoder`` is a local path or a Hugging Face id of an encoder that
    ``transformers.AutoModel`` loads and that returns patch tokens, such as DINOv2 or SigLIP.
    Frames are resized to ``image_size`` and the patch features are average-pooled to
    ``grid x grid`` tokens.

    The encoder's widths and input statistics are read from its config files when the model
    is built. Give ``token_dim``, ``patch_size`` and ``image_size`` in the config to build
    without those files, for instance where only a trained checkpoint is at hand.
    """

    def __init__(
        self,
        encoder: str,
        grid: int = 4,
        image_size: Optional[int] = None,
        token_dim: Optional[int] = None,
        patch_size: Optional[int] = None,
    ):
        self.encoder = encoder
        self.grid = int(grid)
        self.tokens_per_frame = self.grid**2
        if token_dim is None or patch_size is None or image_size is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(encoder)
            config = getattr(config, "vision_config", config)  # two-tower checkpoints such as SigLIP
            token_dim = token_dim or config.hidden_size
            patch_size = patch_size or config.patch_size
            image_size = image_size or config.image_size
        self.token_dim, self.patch_size = int(token_dim), int(patch_size)
        self.image_size = (int(image_size) // self.patch_size) * self.patch_size
        self._frozen: list = []  # [model, mean, std] once loaded; a list keeps the model out of the module tree

    def _load(self, device: torch.device):
        if not self._frozen:
            from transformers import AutoImageProcessor, AutoModel

            model = AutoModel.from_pretrained(self.encoder)
            model = getattr(model, "vision_model", model)
            processor = AutoImageProcessor.from_pretrained(self.encoder)
            mean = torch.tensor(processor.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(processor.image_std, dtype=torch.float32).view(1, 3, 1, 1)
            self._frozen.extend([model.eval().requires_grad_(False), mean, std])
        if next(self._frozen[0].parameters()).device != device:
            self._frozen[0].to(device)
            self._frozen[1], self._frozen[2] = self._frozen[1].to(device), self._frozen[2].to(device)
        return self._frozen

    @torch.no_grad()
    def __call__(self, frames: Tensor) -> Tensor:
        model, mean, std = self._load(frames.device)
        side = self.image_size
        pixels = F.interpolate(frames.float(), size=(side, side), mode="bilinear", align_corners=False, antialias=True)
        pixels = ((pixels + 1.0) / 2.0 - mean) / std
        with torch.autocast(device_type=frames.device.type, enabled=False):
            tokens = model(pixel_values=pixels).last_hidden_state.float()
        count = (side // self.patch_size) ** 2
        patches = tokens[:, -count:]  # class and register tokens come first; drop them
        grid = patches.transpose(1, 2).reshape(frames.shape[0], -1, side // self.patch_size, side // self.patch_size)
        return F.adaptive_avg_pool2d(grid, self.grid).flatten(2).transpose(1, 2)
