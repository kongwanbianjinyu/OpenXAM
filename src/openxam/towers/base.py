"""What every tower provides to the core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import torch
from torch import Tensor, nn

from openxam.core.plan import Plan


@dataclass
class TowerState:
    """What a tower carries through the layer loop for one forward pass."""

    tokens: Tensor
    lengths: dict[str, int]
    frame_tokens: int = 1
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> Optional[Tensor]:
        """Which tokens are real, as [B, S], when some samples are padded. None means all of them."""
        return self.extras.get("valid")


class Tower(nn.Module):
    """A stack of layers that one or more streams run through.

    Training calls ``prepare``, ``add_noise``, ``add_optional_noise`` and ``embed``, then the
    driver alternates ``qkv`` and ``finish`` layer by layer, and ``readout`` and ``flow_loss``
    close the step. A tower that attends only to itself runs ``run_block`` instead of the
    two halves. Inference calls ``start`` and ``embed_step`` instead of the first ones.
    """

    num_layers: int
    num_heads: int
    head_dim: int
    token_dim: int  # the width of a token, which need not be heads times head size
    attention_backend: str
    use_gradient_checkpointing: bool = False
    takes_instruction: bool = False  # True for a tower that reads the instruction as its own tokens

    def prepare(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Turn a raw batch into clean model inputs."""
        raise NotImplementedError

    def add_noise(self, batch: dict[str, Any], plan: Plan, timesteps: dict) -> None:
        """Add noise to the streams the plan makes noisy, and keep the training targets."""
        raise NotImplementedError

    def add_optional_noise(self, batch: dict[str, Any], plan: Plan) -> None:
        """Add noise to the streams that only sometimes get it. By default there are none."""

    def embed(self, batch: Mapping[str, Any], context: "Context") -> TowerState:
        """Turn the (noisy) inputs of a training step into tokens."""
        raise NotImplementedError

    def qkv(self, layer: int, x: Tensor, state: TowerState) -> tuple[Tensor, Tensor, Tensor, Any]:
        """The part of a layer before attention: q, k, v of shape [B, S, H*D], and what ``finish`` needs."""
        raise NotImplementedError

    def finish(self, layer: int, attn_out: Tensor, carry: Any, state: TowerState) -> Tensor:
        """The part of a layer after attention."""
        raise NotImplementedError

    def run_block(self, layer: int, x: Tensor, mask: Any, state: TowerState) -> Tensor:
        """One whole layer, for a tower that attends only to itself."""
        raise NotImplementedError

    def readout(self, stream: str, x: Tensor, state: TowerState) -> Tensor:
        """The prediction for one stream."""
        raise NotImplementedError

    def flow_loss(self, stream: str, prediction: Tensor, batch: Mapping[str, Any]) -> Tensor:
        """The flow-matching loss of one stream."""
        raise NotImplementedError

    def start(self, stream: str, request: Mapping[str, Any]) -> Tensor:
        """The noise a stream starts from at inference."""
        raise NotImplementedError

    def embed_step(
        self,
        plan: Plan,
        request: Mapping[str, Any],
        latents: Mapping[str, Tensor],
        timesteps: Mapping[str, Tensor],
    ) -> TowerState:
        """Turn the inputs of one inference step into tokens."""
        raise NotImplementedError

    def after_step(self, stream: str, latent: Tensor, request: Mapping[str, Any]) -> Tensor:
        """Adjust a stream after a solver step. By default nothing changes."""
        return latent

    def encode_request(self, request: dict[str, Any]) -> None:
        """Add what this tower needs to an inference request. By default nothing."""

    def project_context(self, context: Tensor) -> Optional[Tensor]:
        """The context as this tower reads it. A tower without cross-attention returns None."""
        return None

    def project_features(self, features: Tensor) -> Tensor:
        """Features of another tower, as this tower reads them through cross-attention."""
        raise NotImplementedError

    def feature_mask(self, batch: Mapping[str, Any], state: TowerState) -> Optional[Tensor]:
        """Which of this tower's tokens others may read as features. None means all of them."""
        return None

    def as_features(self, layer: int, x: Tensor, state: TowerState) -> Tensor:
        """The output of one layer, as another tower reads it. By default unchanged."""
        return x

    def encode_text(self, prompts: Any) -> Optional[tuple[Tensor, Tensor]]:
        """The instructions as this tower reads them itself, with their mask. None: it reads no text."""
        return None

    def checkpoint_parts(self) -> dict[str, nn.Module]:
        """This tower's trained modules, by the name a checkpoint gives them."""
        raise NotImplementedError


@dataclass
class Context:
    """A fixed sequence the towers read through cross-attention."""

    tokens: Tensor
    mask: Optional[Tensor]
    projected: bool = False
    kv_cache: Optional[tuple] = None


def visible_keys(mask: Any, valid: Optional[Tensor]) -> Any:
    """The attention mask once padded keys are hidden: ``mask`` itself when no sample is padded.

    ``mask`` is the structure every sample shares, [Q, K] or None for everything, and
    ``valid`` says per sample which keys are real, [B, K]. The result is then [B, Q, K].
    """
    if valid is None:
        return mask
    if mask is None:
        return valid[:, None, :]
    return mask.dense.to(valid.device)[None] & valid[:, None, :]


def key_validity(states: Any, batch: int, device: torch.device) -> Optional[Tensor]:
    """Which keys of these towers, laid end to end, are real. None when every one is."""
    states = list(states)
    if all(state.valid is None for state in states):
        return None
    parts = []
    for state in states:
        length = sum(state.lengths.values())
        real = state.valid
        parts.append(torch.ones(batch, length, dtype=torch.bool, device=device) if real is None else real.to(device))
    return torch.cat(parts, dim=1)


def shared_timestep(
    stream: str,
    plan: Plan,
    timesteps: dict,
    sample: Callable[[], Tensor],
) -> Tensor:
    """A noise level for ``stream``, shared with the streams it is tied to."""
    for group in plan.tie:
        if stream in group:
            if group not in timesteps:
                timesteps[group] = sample()
            return timesteps[group]
    return sample()


def flow_weighted_mean(per_sample: Tensor, scheduler: Any, timestep: Tensor) -> Tensor:
    weight = scheduler.training_weight(timestep).to(per_sample.device, dtype=per_sample.dtype)
    return (per_sample * weight).mean()
