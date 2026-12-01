from typing import Optional, Sequence

import torch
import torch.nn as nn
import torchvision.transforms as TF
import torchvision.transforms.functional as F


class ToTensor(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        x = x.to(torch.float32) / 255.0
        return x

class Pad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode='constant'):
        super().__init__()
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
        self.pad = TF.Pad(padding=tuple(padding), fill=fill, padding_mode=padding_mode)
    
    def forward(self, x: torch.Tensor):
        assert x.ndim == 4, "Can only pad tensor of 4 dims."
        return self.pad(x)


class VideoAugmentation(nn.Module):
    """Train-time augmentation of the camera clips of one sample, as in JAM's LIBERO recipes.

    One draw with probability ``p`` decides whether the sample is augmented at all. If it is, every
    camera draws its own type and parameters, and those are applied to all frames of that camera,
    so a clip stays consistent in time. The frames a future loss takes its target from are
    augmented with the rest.

    A type is drawn uniformly from ``augment_types`` (repeat a name to weight it):
    ``color_only`` (colour jitter in random order, gamma, exposure), ``corrupt_only`` (Gaussian
    noise, one map for all frames) or ``both``. Whatever the type, a random resized crop and a
    rotation follow. Leave an option out to skip that step.

        color_jitter:         {brightness, contrast, saturation, hue}
        gamma:                {range: [low, high]}
        exposure:             {ev_range: [low, high]}       # multiplies by 2 ** ev
        gaussian_noise:       {std}
        random_resized_crop:  {scale: [low, high]}          # of each side; the aspect ratio is kept
        rotate:               {degrees, fill: mean | <number>}

    Clips are float tensors ``[T, C, H, W]`` in [0, 1].
    """

    TYPES = ("corrupt_only", "color_only", "both")

    def __init__(
        self,
        p: float = 1.0,
        augment_types: Sequence[str] = TYPES,
        color_jitter: Optional[dict] = None,
        gamma: Optional[dict] = None,
        exposure: Optional[dict] = None,
        gaussian_noise: Optional[dict] = None,
        random_resized_crop: Optional[dict] = None,
        rotate: Optional[dict] = None,
    ):
        super().__init__()
        unknown = sorted(set(augment_types) - set(self.TYPES))
        if unknown or not augment_types:
            raise ValueError(f"`augment_types` takes names from {list(self.TYPES)}, got {list(augment_types)}.")
        self.p = float(p)
        self.augment_types = tuple(augment_types)
        self.color_jitter = dict(color_jitter or {})
        self.gamma = dict(gamma or {})
        self.exposure = dict(exposure or {})
        self.gaussian_noise = dict(gaussian_noise or {})
        self.random_resized_crop = dict(random_resized_crop or {})
        self.rotate = dict(rotate or {})

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return float(torch.empty(()).uniform_(float(low), float(high)))

    def _color(self, clip: torch.Tensor) -> torch.Tensor:
        steps = []
        for name, adjust in (("brightness", F.adjust_brightness), ("contrast", F.adjust_contrast), ("saturation", F.adjust_saturation)):
            amount = float(self.color_jitter.get(name, 0.0))
            if amount > 0:
                factor = self._uniform(max(0.0, 1.0 - amount), 1.0 + amount)
                steps.append(lambda x, adjust=adjust, factor=factor: adjust(x, factor))
        hue = min(float(self.color_jitter.get("hue", 0.0)), 0.5)
        if hue > 0:
            shift = self._uniform(-hue, hue)
            steps.append(lambda x, shift=shift: F.adjust_hue(x, shift))
        for index in torch.randperm(len(steps)).tolist():
            clip = steps[index](clip)
        if self.gamma:
            low, high = self.gamma["range"]
            clip = F.adjust_gamma(clip.clamp(0.0, 1.0), gamma=self._uniform(low, high))
        if self.exposure:
            low, high = self.exposure["ev_range"]
            clip = clip * 2.0 ** self._uniform(low, high)
        return clip

    def _noise(self, clip: torch.Tensor) -> torch.Tensor:
        if not self.gaussian_noise:
            return clip
        return clip + torch.randn((1, *clip.shape[1:]), dtype=clip.dtype) * float(self.gaussian_noise["std"])

    def _crop(self, clip: torch.Tensor) -> torch.Tensor:
        if not self.random_resized_crop:
            return clip
        height, width = clip.shape[-2:]
        low, high = self.random_resized_crop["scale"]
        scale = self._uniform(low, high)
        crop_h = max(1, min(height, round(height * scale)))
        crop_w = max(1, min(width, round(width * scale)))
        top = int(torch.randint(0, height - crop_h + 1, ()))
        left = int(torch.randint(0, width - crop_w + 1, ()))
        return F.resized_crop(clip, top, left, crop_h, crop_w, [height, width],
                              interpolation=F.InterpolationMode.BILINEAR, antialias=True)

    def _rotate(self, clip: torch.Tensor) -> torch.Tensor:
        if not self.rotate:
            return clip
        degrees = float(self.rotate["degrees"])
        fill = self.rotate.get("fill", "mean")
        fill = float(clip.mean()) if fill == "mean" else float(fill)
        return F.rotate(clip, angle=self._uniform(-degrees, degrees), interpolation=F.InterpolationMode.BILINEAR, fill=fill)

    def augment(self, clip: torch.Tensor) -> torch.Tensor:
        """One camera's clip, with one set of parameters for all its frames."""
        kind = self.augment_types[int(torch.randint(0, len(self.augment_types), ()))]
        if kind in ("color_only", "both"):
            clip = self._color(clip)
        if kind in ("corrupt_only", "both"):
            clip = self._noise(clip)
        return self._rotate(self._crop(clip)).clamp(0.0, 1.0)

    def forward(self, cameras: Sequence[torch.Tensor]) -> list:
        """The clips of the cameras of one sample, each ``[T, C, H, W]``."""
        cameras = list(cameras)
        for clip in cameras:
            if clip.ndim != 4 or not torch.is_floating_point(clip):
                raise ValueError(f"A camera clip is a float tensor [T, C, H, W], got {clip.dtype} {tuple(clip.shape)}.")
        if float(torch.rand(())) >= self.p:
            return cameras
        return [self.augment(clip) for clip in cameras]
