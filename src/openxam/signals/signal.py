"""A future signal: predict a target computed from future frames from the tokens of a stream."""

from __future__ import annotations

import inspect
from typing import Callable, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from openxam.core.spec import DEPTH, FEATURE, OPTICAL_FLOW, PIXEL, TOKEN_HEAD, LossSpec, ModelSpec, Problem, SpecError

from .predictors import QueryPredictor, TokenPredictor
from .targets import DepthTarget, OpticalFlowTarget, PixelPatchTarget, VisionFeatureTarget

# Loss type -> the class that computes its target.
TARGETS: dict[str, Callable] = {
    FEATURE: VisionFeatureTarget,
    PIXEL: PixelPatchTarget,
    DEPTH: DepthTarget,
    OPTICAL_FLOW: OpticalFlowTarget,
}

METRICS = ("mse", "cosine", "smooth_l1")
# Options every signal takes; all others are handed to its target.
COMMON_OPTIONS = ("name", "target", "frames", "metric", "normalize_target", "predictor", "may_see_target", "layer", "head")


def register_target(loss_type: str, target_cls: Callable) -> None:
    """Make ``target_cls`` the target of losses of type ``loss_type``.

    The type must also be listed in ``openxam.core.spec.SIGNAL_LOSSES``, which keeps the spec
    checkable without PyTorch.
    """
    TARGETS[loss_type] = target_cls


class FutureSignal(nn.Module):
    """Predicts the target tokens of chosen future frames from a stream's tokens.

    Options in the loss entry, besides those of the target:

        frames:            frames of the clip to predict. 0 is the current frame, -1 the last. Default [-1].
                           With ``target: first_frame`` the current frame is the target instead.
        metric:            ``mse`` (default), ``cosine`` or ``smooth_l1``.
        normalize_target:  standardize each target token over its channels first.
        layer:             the layer of the tower whose output is read, counted from 0. Default: the last.
        head:              ``query`` (default): learned queries, one per target token, read the stream's
                           tokens. ``tokenwise``: every token of the stream predicts the target token at
                           its place (the head of JAM); the target then needs the stream's token grid.
        predictor:         ``{dim, depth, heads, dropout}`` of the head; ``tokenwise`` also takes ``ffn_dim``.
    """

    def __init__(self, loss: LossSpec, hidden_dim: int):
        super().__init__()
        options = dict(loss.options)
        where = f"losses: {loss.label}"
        self.frames = loss.frames
        self.metric = str(options.get("metric", "mse"))
        if self.metric not in METRICS:
            raise SpecError([Problem("signal", f"{where}: unknown metric {self.metric!r}; available: {list(METRICS)}")])
        self.normalize_target = bool(options.get("normalize_target", False))

        target_cls = TARGETS[loss.type]
        target_options = {key: value for key, value in options.items() if key not in COMMON_OPTIONS}
        accepted = set(inspect.signature(target_cls.__init__).parameters) - {"self"}
        unknown = sorted(set(target_options) - accepted)
        if unknown:
            raise SpecError(
                [Problem("signal", f"{where}: unknown options {unknown}; a {loss.type} signal takes "
                                   f"{sorted(accepted | set(COMMON_OPTIONS))}")]
            )
        self.target = target_cls(**target_options)  # a plain object: nothing to train or to save
        self.label = where
        self.tokenwise = loss.head == TOKEN_HEAD
        if self.tokenwise:
            self.predictor = TokenPredictor(
                hidden_dim, self.target.token_dim, num_frames=len(self.frames), **dict(options.get("predictor") or {})
            )
        else:
            self.predictor = QueryPredictor(
                hidden_dim,
                self.target.token_dim,
                num_queries=len(self.frames) * self.target.tokens_per_frame,
                **dict(options.get("predictor") or {}),
            )

    def _distance(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Distance of every predicted token to its target, ``[B, K]``."""
        if self.metric == "cosine":
            return 1.0 - F.cosine_similarity(prediction, target, dim=-1)
        if self.metric == "smooth_l1":
            return F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=-1)
        return F.mse_loss(prediction, target, reduction="none").mean(dim=-1)

    def forward(
        self,
        tokens: Tensor,
        video: Tensor,
        image_is_pad: Optional[Tensor] = None,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """The loss of one batch.

        Args:
            tokens: ``[B, L, hidden_dim]`` tokens of the stream the prediction is read from.
            video: ``[B, 3, T, H, W]`` in [-1, 1], the clip the model was given.
            image_is_pad: optional ``[B, T]``, True for frames past the end of an episode.
                Their predictions are left out of the loss.
            token_mask: optional ``[B, L]``, True for real tokens, when samples are padded
                to a common length. The prediction does not read the padded ones.
        """
        size, length = video.shape[0], video.shape[2]
        indices = [frame % length for frame in self.frames]
        if self.tokenwise and tokens.shape[1] != self.target.tokens_per_frame:
            raise ValueError(
                f"{self.label}: `head: tokenwise` predicts one target token per token of the stream, but the "
                f"stream has {tokens.shape[1]} tokens and the target {self.target.tokens_per_frame} per frame. "
                "Give the target the stream's grid, or use `head: query`."
            )
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            frames = video[:, :, indices].to(device=tokens.device).transpose(1, 2).flatten(0, 1)
            reference = getattr(self.target, "reference", None)
            if reference is None:
                target = self.target(frames)
            else:  # a target measured against an earlier frame, such as optical flow
                before = [0 if reference == "current" else max(index - 1, 0) for index in indices]
                earlier = video[:, :, before].to(device=tokens.device).transpose(1, 2).flatten(0, 1)
                target = self.target(frames, earlier)
            target = target.reshape(size, -1, self.target.token_dim)
            if self.normalize_target:
                target = F.layer_norm(target, target.shape[-1:])
            # The predictor runs in the precision of its own weights: float32, or bfloat16 when the
            # launcher converts the whole model, as DeepSpeed does. The loss is in float32 either way.
            precision = next(self.predictor.parameters()).dtype
            distance = self._distance(self.predictor(tokens.to(precision), token_mask).float(), target.float())
            padded_tokens = self.tokenwise and token_mask is not None
            if image_is_pad is None and not padded_tokens:
                return distance.mean()
            weight = torch.ones_like(distance)
            if image_is_pad is not None:
                real = ~image_is_pad[:, indices].to(device=tokens.device, dtype=torch.bool)
                weight = weight * real.repeat_interleave(self.target.tokens_per_frame, dim=1).to(distance.dtype)
            if padded_tokens:  # a padded token of the stream predicts nothing
                weight = weight * token_mask.to(device=tokens.device, dtype=distance.dtype).repeat(1, len(indices))
            return (distance * weight).sum() / weight.sum().clamp(min=1.0)


def build_signals(spec: ModelSpec, hidden_dims: Mapping[str, int]) -> nn.ModuleDict:
    """The signals of a spec, by label. ``hidden_dims`` gives the token width of every tower."""
    return nn.ModuleDict(
        {
            loss.label: FutureSignal(loss, hidden_dims[spec.streams[loss.stream].tower])
            for loss in spec.losses
            if loss.is_signal
        }
    )
