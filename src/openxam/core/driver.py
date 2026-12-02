"""Run towers together, layer by layer."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from openxam.model.component.attention import (
    AttentionSegment,
    StructuredAttentionMask,
    build_structured_attention_mask,
    run_attention,
)
from openxam.towers.base import Tower, TowerState, key_validity, visible_keys

from .plan import Plan, Segment


def attention_structure(
    plan: Plan,
    states: Mapping[str, TowerState],
    device: torch.device,
) -> tuple[tuple[Segment, ...], StructuredAttentionMask]:
    """The compiled segments for these token lengths, and the mask attention runs on."""
    lengths: dict[str, int] = {}
    frame_tokens = 1
    for state in states.values():
        lengths.update(state.lengths)
        frame_tokens = max(frame_tokens, state.frame_tokens)
    segments = plan.segments(lengths, frame_tokens)
    total = sum(lengths.values())
    mask = build_structured_attention_mask(
        query_len=total,
        key_len=total,
        segments=[AttentionSegment(s.query_start, s.query_end, s.key_ranges) for s in segments],
        device=device,
    )
    return segments, mask


def _attend_cutting_gradients(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: StructuredAttentionMask,
    segments: Sequence[Segment],
    valid: Optional[Tensor],
    num_heads: int,
    backend: str,
) -> Tensor:
    """Attention in which some rows read some keys and values detached.

    Rows that cut nothing run together, in one call per run of such rows. Each segment
    that cuts a read runs on its own, on the keys it reads.
    """
    outputs = []
    index = 0
    while index < len(segments):
        segment = segments[index]
        if not segment.no_grad:
            last = index
            while last + 1 < len(segments) and not segments[last + 1].no_grad:
                last += 1
            rows = (segment.query_start, segments[last].query_end)
            visible = visible_keys(mask.slice(rows[0], rows[1]), valid)
            outputs.append(
                run_attention(q[:, rows[0] : rows[1]], k, v, num_heads=num_heads, attention_mask=visible, backend=backend)
            )
            index = last + 1
            continue
        keys, values, real = [], [], []
        for start, end in segment.key_ranges:
            held = (start, end) in segment.no_grad
            keys.append(k[:, start:end].detach() if held else k[:, start:end])
            values.append(v[:, start:end].detach() if held else v[:, start:end])
            if valid is not None:
                real.append(valid[:, start:end])
        outputs.append(
            run_attention(
                q[:, segment.query_start : segment.query_end],
                torch.cat(keys, dim=1),
                torch.cat(values, dim=1),
                num_heads=num_heads,
                attention_mask=torch.cat(real, dim=1)[:, None, :] if real else None,
                backend=backend,
            )
        )
        index += 1
    return torch.cat(outputs, dim=1)


def run_layers(
    towers: Mapping[str, Tower],
    states: Mapping[str, TowerState],
    mask: StructuredAttentionMask,
    segments: Sequence[Segment],
    *,
    cached_kv: Optional[Sequence[tuple[Tensor, Tensor]]] = None,
    cached_valid: Optional[Tensor] = None,
    keep_kv: bool = False,
    capture: Optional[Mapping[str, int]] = None,
    stop_after_capture: bool = False,
    taps: Optional[dict[tuple[str, int], Optional[Tensor]]] = None,
) -> tuple[dict[str, Tensor], list[tuple[Tensor, Tensor]], dict[str, Tensor]]:
    """Advance the towers through every layer, sharing one attention per layer.

    ``cached_kv`` holds the keys and values of towers that sit in front of these ones in
    the sequence and already ran. ``mask`` must then cover only the rows of ``towers``.
    ``cached_valid`` says which of those cached keys are real, when some samples are padded.
    With ``keep_kv`` the keys and values of every layer come back for later reuse.
    ``capture`` names a layer per tower whose output comes back as that tower's features,
    and with ``stop_after_capture`` the layers after the last of them are skipped.
    ``taps`` is filled in place: for every key ``(tower, layer)`` it holds, the tokens of that
    tower as that layer leaves them. A loss reads them when it is put on a layer in the middle.

    A tower attending only to itself runs its blocks whole. Its rotary embedding is then
    computed in the model's precision rather than in float32, as the EasyWAM classes do.
    """
    names = list(towers)
    first = towers[names[0]]
    capture = capture or {}
    # Cutting a read only matters to gradients, so without them every row runs the plain way.
    has_cut = torch.is_grad_enabled() and any(segment.no_grad for segment in segments)
    alone = len(names) == 1 and cached_kv is None and not keep_kv and not has_cut
    use_checkpoint = any(tower.use_gradient_checkpointing for tower in towers.values())
    layers = max(capture.values()) + 1 if capture and stop_after_capture else first.num_layers
    kept: list[tuple[Tensor, Tensor]] = []
    features: dict[str, Tensor] = {}

    # Samples padded to a common length: their padded tokens must not be read as keys.
    batch = states[names[0]].tokens.shape[0]
    device = states[names[0]].tokens.device
    valid = key_validity([states[name] for name in names], batch, device)
    if cached_kv is not None and (valid is not None or cached_valid is not None):
        own = sum(sum(states[name].lengths.values()) for name in names)
        ahead = mask.shape[1] - own
        front = torch.ones(batch, ahead, dtype=torch.bool, device=device) if cached_valid is None else cached_valid.to(device)
        back = torch.ones(batch, own, dtype=torch.bool, device=device) if valid is None else valid
        valid = torch.cat([front, back], dim=1)

    def whole_layer(layer: int, x: Tensor) -> tuple[Tensor]:
        visible = None if mask.is_fully_valid else mask
        return (first.run_block(layer, x, visible, states[names[0]]),)

    def split_layer(layer: int, *tokens: Tensor) -> tuple[Tensor, ...]:
        queries, keys, values, carries = [], [], [], []
        for name, x in zip(names, tokens):
            q, k, v, carry = towers[name].qkv(layer, x, states[name])
            queries.append(q)
            keys.append(k)
            values.append(v)
            carries.append(carry)
        q = torch.cat(queries, dim=1)
        k = torch.cat(keys, dim=1)
        v = torch.cat(values, dim=1)
        if keep_kv:
            kept.append((k, v))
        if cached_kv is not None:
            k = torch.cat([cached_kv[layer][0], k], dim=1)
            v = torch.cat([cached_kv[layer][1], v], dim=1)
        if has_cut:
            mixed = _attend_cutting_gradients(q, k, v, mask, segments, valid, first.num_heads, first.attention_backend)
        else:
            mixed = run_attention(
                q,
                k,
                v,
                num_heads=first.num_heads,
                attention_mask=visible_keys(mask.to(device=q.device), valid),
                backend=first.attention_backend,
            )
        outputs, start = [], 0
        for name, x, carry in zip(names, tokens, carries):
            end = start + x.shape[1]
            outputs.append(towers[name].finish(layer, mixed[:, start:end], carry, states[name]))
            start = end
        return tuple(outputs)

    one_layer = whole_layer if alone else split_layer
    tokens = tuple(states[name].tokens for name in names)
    for layer in range(layers):
        if use_checkpoint and torch.is_grad_enabled():
            tokens = checkpoint(one_layer, layer, *tokens, use_reentrant=False)
        else:
            tokens = one_layer(layer, *tokens)
        features.update(
            {
                name: towers[name].as_features(layer, x, states[name])
                for name, x in zip(names, tokens)
                if capture.get(name) == layer
            }
        )
        if taps:
            for name, x in zip(names, tokens):
                if (name, layer) in taps:
                    taps[(name, layer)] = x
    return dict(zip(names, tokens)), kept, features
