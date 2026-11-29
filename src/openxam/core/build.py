"""Build an XAMModel from a spec and the backbone configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch
from torch import nn

from openxam.model.backbone import load_easywam_backbone, normalize_backbone_config
from openxam.model.backbone.protocol import BLOCK_PROTOCOL_STANDARD
from openxam.model.component.action_dit import ActionDecoder, ActionDiT, ActionEncoder, StateEncoder
from openxam.model.schedulers.factory import build_video_schedulers
from openxam.model.schedulers.scheduler_continuous import ContinuousFlowMatchScheduler
from openxam.towers.action import ACTION, ActionTower
from openxam.towers.unified import UnifiedTower
from openxam.towers.vlm import load_qwen3_vl
from openxam.towers.wan import FUTURE_FRAMES, WanTower

from .model import XAMModel
from .spec import ABSENT, FRAME_CAUSAL, ModelSpec

SPEC_DIR = Path(__file__).resolve().parents[3] / "configs" / "xam"


def load_spec(spec: Union[str, Path, ModelSpec]) -> ModelSpec:
    """A spec given as itself, as a path, or by its name in ``configs/xam``."""
    if isinstance(spec, ModelSpec):
        return spec
    path = Path(spec)
    if path.suffix != ".yaml":
        path = SPEC_DIR / f"{path}.yaml"
    return ModelSpec.load(path)


def video_visibility(spec: ModelSpec) -> str:
    """The backbone's ``video_attention_mask_mode`` that the read table corresponds to."""
    if any(read.source == FUTURE_FRAMES for read in spec.reads["obs"]):
        return "bidirectional"
    if any(read.pattern == FRAME_CAUSAL for read in spec.reads[FUTURE_FRAMES]):
        return "per_frame_causal"
    return "first_frame_causal"


def video_clips(spec: ModelSpec) -> tuple[tuple[str, str], ...]:
    """The video tower's clips: each a current-frame stream and the future-frames stream after it."""
    streams = [stream for stream in spec.streams.values() if stream.tower == "video"]
    firsts = [stream.name for stream in streams if stream.data == ("first_frame",)]
    futures = [stream.name for stream in streams if stream.data == ("future_frames",)]
    if len(firsts) != len(futures):
        raise ValueError(f"Every current frame needs future frames after it, got {firsts} and {futures}.")
    return tuple(zip(firsts, futures))


# Language towers by `kind`: how to load one from the backbone configuration.
LANGUAGE_KINDS = {"qwen3_vl": load_qwen3_vl}


def language_towers(spec: ModelSpec) -> list[str]:
    return [name for name, tower in spec.towers.items() if tower.kind in LANGUAGE_KINDS]


def build_model(
    spec: Union[str, Path, ModelSpec],
    *,
    backbone: Mapping[str, Any],
    action_dit_config: Optional[Mapping[str, Any]] = None,
    action_dim: Optional[int] = None,
    action_dit_pretrained_path: Optional[str] = None,
    state_dim: Optional[int] = None,
    projector_hidden_dim: int = 64,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler: Optional[Mapping[str, Any]] = None,
    action_scheduler: Optional[Mapping[str, Any]] = None,
    model_variant: Optional[str] = None,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> XAMModel:
    spec = load_spec(spec)
    if language_towers(spec):
        return _build_language_model(
            spec,
            backbone,
            action_dit_config,
            state_dim,
            projector_hidden_dim,
            action_scheduler,
            model_variant,
            device,
            torch_dtype,
        )
    config = normalize_backbone_config(backbone)
    components = load_easywam_backbone(
        config,
        device=device,
        torch_dtype=torch_dtype,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
    )
    if components.block_protocol != BLOCK_PROTOCOL_STANDARD:
        raise NotImplementedError(f"Backbone {config['name']!r} is not migrated yet.")
    video = components.dit
    if video.video_attention_mask_mode != video_visibility(spec):
        raise ValueError(
            f"The read table means video visibility {video_visibility(spec)!r}, but the backbone "
            f"is configured for {video.video_attention_mask_mode!r}."
        )

    video_config = dict(video_scheduler or {})
    train_video, infer_video = build_video_schedulers(
        family=video.scheduler_family,
        config=config.get("video_scheduler"),
        num_train_timesteps=int(video_config.get("num_train_timesteps", 1000)),
        train_shift=float(video_config.get("train_shift", 5.0)),
        infer_shift=float(video_config.get("infer_shift", 5.0)),
    )
    noise_first_frame = bool(spec.towers["video"].options.get("noise_first_frame", False))
    if spec.streams[ACTION].tower == "video":
        if action_dim is None or state_dim is None:
            raise ValueError("A single tower needs `action_dim` and `state_dim`.")
        width, projector = int(video.hidden_dim), int(projector_hidden_dim)
        parts = (
            StateEncoder(state_dim=int(state_dim), hidden_dim=width, projector_hidden_dim=projector),
            ActionEncoder(action_dim=int(action_dim), hidden_dim=width, projector_hidden_dim=projector),
            ActionDecoder(hidden_dim=width, action_dim=int(action_dim), projector_hidden_dim=projector),
        )
        towers = {
            "video": UnifiedTower(
                video,
                components.vae,
                *(part.to(device=device, dtype=torch_dtype) for part in parts),
                train_video,
                infer_video,
                action_dim=int(action_dim),
                noise_first_frame=noise_first_frame,
            )
        }
    else:
        if action_dit_config is None:
            raise ValueError("A separate action tower needs `action_dit_config`.")
        towers = {
            "video": WanTower(
                video,
                components.vae,
                train_video,
                infer_video,
                clips=video_clips(spec),
                noise_first_frame=noise_first_frame,
                encode_future=any(mode.state(future) != ABSENT for mode in spec.train for _, future in video_clips(spec)),
            ),
            "action": _action_tower(
                spec,
                video,
                action_dit_config,
                action_dit_pretrained_path,
                state_dim,
                projector_hidden_dim,
                skip_dit_load_from_pretrain,
                action_scheduler,
                device,
                torch_dtype,
            ),
        }

    return XAMModel(
        spec,
        towers,
        text_encoder=components.text_encoder,
        tokenizer=components.tokenizer,
        backbone_name=config["name"],
        model_variant=model_variant,
        device=device,
        torch_dtype=torch_dtype,
    )


def _build_language_model(
    spec: ModelSpec,
    backbone: Mapping[str, Any],
    action_dit_config: Optional[Mapping[str, Any]],
    state_dim: Optional[int],
    projector_hidden_dim: int,
    action_scheduler: Optional[Mapping[str, Any]],
    model_variant: Optional[str],
    device: str,
    torch_dtype: torch.dtype,
) -> XAMModel:
    """A language tower and an action tower built to its shape: a VLA."""
    names = language_towers(spec)
    if len(names) != 1 or set(spec.towers) != {names[0], ACTION}:
        raise NotImplementedError(
            f"A language model is built with one language tower and an `{ACTION}` tower, got {list(spec.towers)}."
        )
    name = names[0]
    streams = [stream.name for stream in spec.streams.values() if stream.tower == name]
    if len(streams) != 1:
        raise NotImplementedError(f"The language tower holds one stream, got {streams}.")
    if action_dit_config is None:
        raise ValueError("A separate action tower needs `action_dit_config`.")
    if spec.towers[ACTION].options.get("init", "random") != "random":
        raise ValueError("Next to a language tower the action tower starts from `init: random`.")
    backbone = dict(backbone)
    tower_spec = spec.towers[name]
    language = LANGUAGE_KINDS[tower_spec.kind](
        backbone["pretrained_path"],
        stream=streams[0],
        trained=tower_spec.train != "frozen",
        device=device,
        torch_dtype=torch_dtype,
        options={**backbone, **tower_spec.options},
    )

    # The action tower takes the language tower's depth and heads when it shares attention with
    # it, so the two can attend to each other. It cross-attends only when it reads features.
    reads_features = ACTION in spec.feature_reads
    config = dict(action_dit_config)
    if not reads_features:
        config.update(num_layers=language.num_layers, num_heads=language.num_heads, attn_head_dim=language.head_dim)
    config.update(cross_attention=reads_features, text_dim=language.token_dim)
    action = ActionDiT.from_pretrained(
        action_dit_config=config,
        action_dit_pretrained_path=None,
        skip_dit_load_from_pretrain=True,
        device=device,
        torch_dtype=torch_dtype,
    )
    action_config = dict(action_scheduler or {})
    steps = int(action_config.get("num_train_timesteps", 1000))
    train_action = ContinuousFlowMatchScheduler(steps, float(action_config.get("train_shift", 5.0)))
    infer_action = ContinuousFlowMatchScheduler(steps, float(action_config.get("infer_shift", 5.0)))
    state_encoder = None
    if state_dim is not None:
        state_encoder = StateEncoder(
            state_dim=int(state_dim),
            hidden_dim=int(action.hidden_dim),
            projector_hidden_dim=int(projector_hidden_dim),
        ).to(device=device, dtype=torch_dtype)
    projector = None
    if reads_features:
        projector = nn.Linear(language.token_dim, int(action.text_dim)).to(device=device, dtype=torch_dtype)
    towers = {name: language, ACTION: ActionTower(action, state_encoder, train_action, infer_action, projector)}
    return XAMModel(
        spec,
        {tower: towers[tower] for tower in spec.towers},
        backbone_name=str(backbone.get("name", tower_spec.kind)),
        model_variant=model_variant,
        device=device,
        torch_dtype=torch_dtype,
    )


def _action_tower(
    spec: ModelSpec,
    video: Any,
    action_dit_config: Mapping[str, Any],
    action_dit_pretrained_path: Optional[str],
    state_dim: Optional[int],
    projector_hidden_dim: int,
    skip_dit_load_from_pretrain: bool,
    action_scheduler: Optional[Mapping[str, Any]],
    device: str,
    torch_dtype: torch.dtype,
) -> ActionTower:
    start = spec.towers[ACTION].options.get("init", "from_video")
    if start not in ("from_video", "random"):
        raise ValueError(f"Unknown action tower `init`: {start!r}")
    action = ActionDiT.from_pretrained(
        action_dit_config=dict(action_dit_config),
        action_dit_pretrained_path=action_dit_pretrained_path if start == "from_video" else None,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        device=device,
        torch_dtype=torch_dtype,
    )
    action_config = dict(action_scheduler or {})
    steps = int(action_config.get("num_train_timesteps", 1000))
    train_action = ContinuousFlowMatchScheduler(steps, float(action_config.get("train_shift", 5.0)))
    infer_action = ContinuousFlowMatchScheduler(steps, float(action_config.get("infer_shift", 5.0)))

    state_encoder = None
    if state_dim is not None:
        state_encoder = StateEncoder(
            state_dim=int(state_dim),
            hidden_dim=int(action.hidden_dim),
            projector_hidden_dim=int(projector_hidden_dim),
        ).to(device=device, dtype=torch_dtype)
    projector = None
    if ACTION in spec.feature_reads:
        projector = nn.Linear(int(video.hidden_dim), int(action.text_dim)).to(device=device, dtype=torch_dtype)
    return ActionTower(action, state_encoder, train_action, infer_action, projector)
