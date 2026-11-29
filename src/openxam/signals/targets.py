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


def _patches(maps: Tensor, grid: int, patch: int) -> Tensor:
    """``[N, C, H, W]`` maps at low resolution, as ``grid x grid`` patches of ``C * patch * patch`` values."""
    side = grid * patch
    small = F.interpolate(maps.float(), size=(side, side), mode="bilinear", align_corners=False, antialias=True)
    return F.unfold(small, kernel_size=patch, stride=patch).transpose(1, 2)


def _views(frames: Tensor, views: int) -> Tensor:
    """Cameras placed side by side in a frame, as separate images: ``[N, C, H, W]`` to ``[views * N, C, H, W / views]``."""
    if frames.shape[-1] % views:
        raise ValueError(f"A frame {frames.shape[-1]} pixels wide does not split into {views} views.")
    return torch.cat(frames.chunk(views, dim=-1), dim=0)


def _view_patches(maps: Tensor, views: int, grid: int, patch: int) -> Tensor:
    """Patches of maps computed per view, with the views side by side again.

    Each view is resized on its own, so nothing blends across the seam between two cameras.
    """
    side = grid * patch
    if side % views:
        raise ValueError(f"`grid * patch` = {side} does not split into {views} views.")
    small = F.interpolate(maps.float(), size=(side, side // views), mode="bilinear", align_corners=False, antialias=True)
    whole = torch.cat(small.chunk(views, dim=0), dim=-1)
    return F.unfold(whole, kernel_size=patch, stride=patch).transpose(1, 2)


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
        return _patches(frames, self.grid, self.patch)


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


class DepthTarget:
    """Depth of a frame from a frozen monocular depth model, as a grid of depth patches.

    ``estimator`` is a local path or a Hugging Face id of a model that
    ``transformers.AutoModelForDepthEstimation`` loads, such as Depth Anything V2. Such models
    give depth up to scale and shift, so every map is shifted to zero median and scaled to unit
    standard deviation. A prediction of zero then has a squared error near one, which keeps the
    loss on the scale of the other signals. ``views`` is the number of cameras placed side by
    side in a frame; each is estimated and normalized on its own, at ``image_size`` pixels on a side.
    """

    def __init__(self, estimator: str, grid: int = 8, patch: int = 4, views: int = 1, image_size: int = 518):
        self.estimator = estimator
        self.grid, self.patch, self.views, self.image_size = int(grid), int(patch), int(views), int(image_size)
        self.tokens_per_frame = self.grid**2
        self.token_dim = self.patch**2
        self._frozen: list = []  # [model, mean, std] once loaded, outside the module tree

    def _load(self, device: torch.device):
        if not self._frozen:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            model = AutoModelForDepthEstimation.from_pretrained(self.estimator)
            processor = AutoImageProcessor.from_pretrained(self.estimator)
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
        images = F.interpolate(
            _views(frames.float(), self.views), size=(side, side), mode="bilinear", align_corners=False, antialias=True
        )
        pixels = ((images + 1.0) / 2.0 - mean) / std
        with torch.autocast(device_type=frames.device.type, enabled=False):
            depth = model(pixel_values=pixels).predicted_depth.float()
        flat = depth.flatten(1)
        flat = flat - flat.median(dim=1, keepdim=True).values
        flat = flat / flat.std(dim=1, keepdim=True).clamp(min=1e-6)
        return _view_patches(flat.view(-1, 1, *depth.shape[-2:]), self.views, self.grid, self.patch)


class OpticalFlowTarget:
    """Optical flow into a frame from a frozen RAFT model, as a grid of flow patches.

    The flow runs from the frame before the chosen one to the chosen one (``reference: previous``,
    the motion at that time), or from the current frame (``reference: current``, the displacement
    since now, which RAFT estimates less reliably the further away the frame is). ``estimator``
    is the path of a torchvision RAFT checkpoint, for the network named by ``model``. Flow is
    measured in units of ``unit`` of the image side, so a patch moving 5% of the side has length 1
    by default. ``views`` is the number of cameras placed side by side in a frame.
    """

    def __init__(
        self,
        estimator: str,
        model: str = "raft_large",
        reference: str = "previous",
        grid: int = 8,
        patch: int = 4,
        views: int = 1,
        image_size: int = 224,
        iterations: int = 12,
        unit: float = 0.05,
    ):
        if reference not in ("previous", "current"):
            raise ValueError(f"`reference` is `previous` or `current`, got {reference!r}")
        if model not in ("raft_large", "raft_small"):
            raise ValueError(f"`model` is `raft_large` or `raft_small`, got {model!r}")
        if int(image_size) % 8:
            raise ValueError(f"RAFT needs an image side divisible by 8, got {image_size}")
        self.estimator, self.model, self.reference = estimator, model, reference
        self.grid, self.patch, self.views, self.image_size = int(grid), int(patch), int(views), int(image_size)
        self.iterations, self.unit = int(iterations), float(unit)
        self.tokens_per_frame = self.grid**2
        self.token_dim = 2 * self.patch**2
        self._frozen: list = []  # [model] once loaded, outside the module tree

    def _load(self, device: torch.device):
        if not self._frozen:
            from torchvision.models import optical_flow

            net = getattr(optical_flow, self.model)(weights=None, progress=False)
            net.load_state_dict(torch.load(self.estimator, map_location="cpu", weights_only=True))
            self._frozen.append(net.eval().requires_grad_(False))
        if next(self._frozen[0].parameters()).device != device:
            self._frozen[0].to(device)
        return self._frozen[0]

    @torch.no_grad()
    def __call__(self, frames: Tensor, earlier: Tensor) -> Tensor:
        """``frames`` are the chosen frames and ``earlier`` the frames the flow starts from."""
        net = self._load(frames.device)
        side = self.image_size

        def images(clip: Tensor) -> Tensor:
            split = _views(clip.float(), self.views)
            return F.interpolate(split, size=(side, side), mode="bilinear", align_corners=False, antialias=True)

        with torch.autocast(device_type=frames.device.type, enabled=False):
            flow = net(images(earlier), images(frames), num_flow_updates=self.iterations)[-1].float()
        return _view_patches(flow / (self.unit * side), self.views, self.grid, self.patch)
