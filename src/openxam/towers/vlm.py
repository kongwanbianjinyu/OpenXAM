"""A vision-language model as a tower: the current frame and the instruction, as one stream.

The stream holds, in the model's own chat layout, the tokens before the image, the image
tokens and the tokens after the image, which carry the instruction. Instructions differ in
length, so the stream is padded on the right and the tower says which tokens are real.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn

from openxam.core.plan import Plan
from openxam.model.component.attention import run_attention

from .base import Tower, TowerState, visible_keys

# Qwen's chat layout for one user turn with one image, and the start of the reply.
QWEN_TEMPLATE = (
    "<|im_start|>user\n<|vision_start|>{image}<|vision_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n"
)
# The datasets and evaluators wrap the task in a sentence written for video captions.
CAPTION_PREFIX = "A video recorded from a robot's point of view executing the following instruction: "


def _rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Qwen3VLTower(Tower):
    """Qwen3-VL, one decoder layer at a time.

    ``model`` is a ``transformers`` ``Qwen3VLModel``. Images arrive as the video towers get
    them, ``[B, 3, H, W]`` in ``[-1, 1]``, and are cut into patches here, at their own size.
    """

    takes_instruction = True

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        stream: str = "prompt",
        trained: bool = False,
        template: str = QWEN_TEMPLATE,
        strip_prefix: Optional[str] = CAPTION_PREFIX,
        image_mean: Sequence[float] = (0.5, 0.5, 0.5),
        image_std: Sequence[float] = (0.5, 0.5, 0.5),
        attention_backend: str = "sdpa",
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if "{image}" not in template or "{instruction}" not in template.split("{image}", 1)[1]:
            raise ValueError("The prompt template needs `{image}` and, after it, `{instruction}`.")
        self.model = model
        self.tokenizer = tokenizer
        self.stream = stream
        self.trained = bool(trained)
        self.before, self.after = template.split("{image}", 1)
        self.strip_prefix = strip_prefix

        text, vision = model.config.text_config, model.config.vision_config
        self.layers = model.language_model.layers
        self.num_layers = len(self.layers)
        self.num_heads = int(text.num_attention_heads)
        self.head_dim = int(getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads)
        self.kv_repeat = self.num_heads // int(text.num_key_value_heads)
        self.token_dim = int(text.hidden_size)
        self.attention_backend = attention_backend
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.patch = int(vision.patch_size)
        self.merge = int(vision.spatial_merge_size)
        self.frames_per_patch = int(vision.temporal_patch_size)

        before = tokenizer(self.before, add_special_tokens=False)["input_ids"] if self.before else []
        self.register_buffer("before_ids", torch.tensor(before, dtype=torch.long), persistent=False)
        self.register_buffer("image_mean", torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        if not self.trained:
            self.model.requires_grad_(False)
            self.model.eval()

    def train(self, mode: bool = True) -> "Qwen3VLTower":
        super().train(mode)
        if not self.trained:
            self.model.eval()
        return self

    @property
    def device(self) -> torch.device:
        return self.model.language_model.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.language_model.embed_tokens.weight.dtype

    def checkpoint_parts(self) -> dict[str, nn.Module]:
        return {"vlm": self.model} if self.trained else {}

    # ---- text ----

    def instruction_ids(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        """Token ids of what follows the image, padded on the right, and which of them are real."""
        texts = []
        for prompt in prompts:
            if self.strip_prefix and prompt.startswith(self.strip_prefix):
                prompt = prompt[len(self.strip_prefix) :]
            texts.append(self.after.format(instruction=prompt))
        rows = [self.tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        if any(len(row) == 0 for row in rows):
            raise ValueError("An instruction gave no tokens.")
        width = max(len(row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.bool)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
            mask[index, : len(row)] = True
        return ids, mask

    def encode_text(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        """The instruction as this tower reads it: the embeddings of its tokens, and which are real."""
        ids, mask = self.instruction_ids(prompts)
        return self.model.language_model.embed_tokens(ids.to(self.device)), mask.to(self.device)

    # ---- images ----

    def patches(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """An image batch as the vision encoder takes it: flat patches and the grid of each image."""
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"Images must be [B, 3, H, W], got {tuple(image.shape)}")
        size, cell = self.patch, self.patch * self.merge
        batch, channels, height, width = image.shape
        if height % cell or width % cell:
            raise ValueError(f"Image sides must be multiples of {cell}, got {height}x{width}.")
        image = ((image.float() + 1.0) / 2.0 - self.image_mean.to(image.device)) / self.image_std.to(image.device)
        rows, columns = height // size, width // size
        # One still image fills every frame of a patch, and patches are listed merge block by merge block.
        x = image[:, None].expand(batch, self.frames_per_patch, channels, height, width)
        x = x.reshape(batch, self.frames_per_patch, channels, rows // self.merge, self.merge, size, columns // self.merge, self.merge, size)
        x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(batch * rows * columns, -1)
        grid = torch.tensor([[1, rows, columns]] * batch, dtype=torch.long, device=image.device)
        return x, grid

    def _see(self, image: Tensor) -> tuple[Tensor, list[Tensor], tuple[int, int]]:
        """Image tokens [B, N, D], the features added to them after the first layers, and the token grid."""
        patches, grid = self.patches(image.to(self.device))
        embeds, deep = self.model.visual(patches.to(self.dtype), grid_thw=grid)
        batch = image.shape[0]
        shape = (int(grid[0, 1]) // self.merge, int(grid[0, 2]) // self.merge)
        return embeds.view(batch, shape[0] * shape[1], -1), [d.view(batch, shape[0] * shape[1], -1) for d in deep], shape

    def positions(self, before: int, grid: tuple[int, int], after: int, device: torch.device) -> Tensor:
        """Position ids [3, 1, S] (time, row, column), as Qwen3-VL assigns them.

        Text counts up on all three. Image tokens share one time and take their row and
        column, and the text after an image continues from the largest position so far.
        """
        rows, columns = grid
        text = torch.arange(before, device=device).expand(3, -1)
        row = torch.arange(rows, device=device).view(-1, 1).expand(-1, columns).flatten()
        column = torch.arange(columns, device=device).view(1, -1).expand(rows, -1).flatten()
        image = torch.stack([torch.zeros_like(row), row, column]) + before
        rest = torch.arange(after, device=device).expand(3, -1) + before + max(rows, columns)
        return torch.cat([text, image, rest], dim=1)[:, None]

    # ---- the stream ----

    def _sequence(self, image: Tensor, text: Tensor, text_mask: Optional[Tensor]) -> TowerState:
        embeds, deep, grid = self._see(image)
        batch, count = embeds.shape[:2]
        before = int(self.before_ids.numel())
        parts = [embeds.to(self.dtype), text.to(device=self.device, dtype=self.dtype)]
        if before:
            start = self.model.language_model.embed_tokens(self.before_ids)
            parts.insert(0, start[None].expand(batch, -1, -1))
        tokens = torch.cat(parts, dim=1)
        positions = self.positions(before, grid, text.shape[1], self.device).expand(3, batch, -1)
        cos, sin = self.model.language_model.rotary_emb(tokens, positions)
        valid = None
        if text_mask is not None and not bool(text_mask.all()):
            real = text_mask.to(device=self.device, dtype=torch.bool)
            valid = torch.cat([real.new_ones(batch, before + count), real], dim=1)
        extras = {"cos": cos, "sin": sin, "deep": deep, "image": (before, before + count), "valid": valid}
        return TowerState(tokens, {self.stream: int(tokens.shape[1])}, 1, extras)

    def prepare(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        prompts = sample.get("prompt")
        if prompts is None:
            raise ValueError("A language tower needs the instructions in `sample['prompt']`.")
        if isinstance(prompts, str):
            prompts = [prompts]
        ids, mask = self.instruction_ids(prompts)
        return {"image": sample["video"][:, :, 0], "ids": ids.to(self.device), "mask": mask.to(self.device)}

    def add_noise(self, batch: dict[str, Any], plan: Plan, timesteps: dict) -> None:
        """Nothing here is noisy."""

    def embed(self, batch: Mapping[str, Any], context: Any) -> TowerState:
        text = self.model.language_model.embed_tokens(batch["ids"])
        return self._sequence(batch["image"], text, batch["mask"])

    def embed_step(
        self,
        plan: Plan,
        request: Mapping[str, Any],
        latents: Mapping[str, Tensor],
        timesteps: Mapping[str, Tensor],
    ) -> TowerState:
        text, mask = request["instruction"]
        return self._sequence(request["input_image"], text, mask)

    # ---- layers ----

    def qkv(self, layer: int, x: Tensor, state: TowerState) -> tuple[Tensor, Tensor, Tensor, Any]:
        block = self.layers[layer]
        attention = block.self_attn
        hidden = block.input_layernorm(x)
        shape = (*hidden.shape[:2], -1, self.head_dim)
        q = attention.q_norm(attention.q_proj(hidden).view(shape))
        k = attention.k_norm(attention.k_proj(hidden).view(shape))
        v = attention.v_proj(hidden).view(shape)
        cos, sin = state.extras["cos"][:, :, None], state.extras["sin"][:, :, None]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if self.kv_repeat > 1:  # fewer key heads than query heads: each one serves several
            k = k.repeat_interleave(self.kv_repeat, dim=2)
            v = v.repeat_interleave(self.kv_repeat, dim=2)
        return q.flatten(2), k.flatten(2), v.flatten(2), x

    def finish(self, layer: int, attn_out: Tensor, carry: Any, state: TowerState) -> Tensor:
        block = self.layers[layer]
        x = carry + block.self_attn.o_proj(attn_out)
        x = x + block.mlp(block.post_attention_layernorm(x))
        deep = state.extras["deep"]
        if layer < len(deep):  # image features of deeper encoder layers, added after the first layers
            start, end = state.extras["image"]
            x = torch.cat([x[:, :start], x[:, start:end] + deep[layer].to(x.dtype), x[:, end:]], dim=1)
        return x

    def run_block(self, layer: int, x: Tensor, mask: Any, state: TowerState) -> Tensor:
        q, k, v, carry = self.qkv(layer, x, state)
        visible = visible_keys(mask, state.extras.get("valid"))
        mixed = run_attention(q, k, v, num_heads=self.num_heads, attention_mask=visible, backend=self.attention_backend)
        return self.finish(layer, mixed, carry, state)

    def as_features(self, layer: int, x: Tensor, state: TowerState) -> Tensor:
        """The last layer is read after the model's final normalization, as its own output is."""
        return self.model.language_model.norm(x) if layer == self.num_layers - 1 else x

    def feature_mask(self, batch: Mapping[str, Any], state: TowerState) -> Optional[Tensor]:
        return state.extras.get("valid")

    def readout(self, stream: str, x: Tensor, state: TowerState) -> Tensor:
        raise ValueError("A language tower has no stream to denoise.")


def load_qwen3_vl(
    path: str,
    *,
    stream: str,
    trained: bool,
    device: str,
    torch_dtype: torch.dtype,
    options: Optional[Mapping[str, Any]] = None,
) -> Qwen3VLTower:
    """Qwen3-VL from a local directory in the Hugging Face layout."""
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    options = dict(options or {})
    # The released files hold the generation model, whose weights sit under `model.`. Loading
    # the bare model from them matches no name and leaves every weight random, with a warning
    # only. So load what the files hold, keep its body, and refuse anything left unset.
    whole, report = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch_dtype, output_loading_info=True)
    unset = [key for key in report["missing_keys"] if not key.startswith("lm_head.")]  # the head is the embedding
    if unset or report["unexpected_keys"] or report["mismatched_keys"]:
        raise ValueError(
            f"Loading {path} left weights unset or unused: missing {unset[:5]}, "
            f"unexpected {report['unexpected_keys'][:5]}, mismatched {report['mismatched_keys'][:5]}."
        )
    tokenizer = AutoTokenizer.from_pretrained(path)
    tower = Qwen3VLTower(
        whole.model,
        tokenizer,
        stream=stream,
        trained=trained,
        attention_backend=str(options.get("attention_backend", "sdpa")),
        use_gradient_checkpointing=bool(options.get("use_gradient_checkpointing", False)),
    )
    return tower.to(device)
