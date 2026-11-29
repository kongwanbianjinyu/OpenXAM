#!/usr/bin/env python
"""Check the Qwen3-VL tower against the released model, on real weights.

The CPU tests compare the tower with a tiny random model. This compares it with
Qwen3-VL-2B-Instruct itself, on a GPU when there is one:

1. Inputs. The released processor (chat template and image processor) and the tower turn the
   same image and instruction into token ids and patches. They must be equal.
2. Layers. The model's own forward pass and the tower's layer loop give the last hidden state
   of the same tokens, once in float32 and once in bfloat16. Reported as the largest
   difference over real tokens, next to the largest value.
3. Time and memory of one forward pass of the tower at batch 1 and 16.

    python tests/gpu/check_qwen3vl.py [--path checkpoints/Qwen3-VL-2B-Instruct] [--height 224 --width 448]

Exit code 0 when the inputs are equal and the float32 difference is below ``--tolerance``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from openxam.core.driver import run_layers  # noqa: E402
from openxam.model.component.attention import AttentionSegment, build_structured_attention_mask  # noqa: E402
from openxam.towers.vlm import load_qwen3_vl  # noqa: E402

PROMPTS = [
    "put the black bowl on the plate",
    "A video recorded from a robot's point of view executing the following instruction: "
    "open the top drawer of the cabinet and put the bowl in it",
]


def causal(length: int, device: torch.device):
    rows = [AttentionSegment(index, index + 1, ((0, index + 1),)) for index in range(length)]
    return build_structured_attention_mask(length, length, rows, device)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=str(ROOT / "checkpoints" / "Qwen3-VL-2B-Instruct"))
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} path={args.path} image={args.height}x{args.width}")

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.path)
    generator = torch.Generator().manual_seed(0)
    pixels = torch.randint(0, 256, (2, 3, args.height, args.width), generator=generator, dtype=torch.uint8)
    image = pixels.float() / 255.0 * 2 - 1
    failed = False

    for dtype in (torch.float32, torch.bfloat16):
        print(f"\n== {dtype}")
        tower = load_qwen3_vl(args.path, stream="prompt", trained=False, device=device, torch_dtype=dtype)
        model = tower.model

        # 1. Inputs, against the released processor.
        ids, mask = tower.instruction_ids(PROMPTS)
        patches, grid = tower.patches(image.to(device))
        count = int(grid[0, 1] * grid[0, 2]) // tower.merge**2
        before = tower.before_ids.cpu()
        for row, prompt in enumerate(PROMPTS):
            task = prompt[len(tower.strip_prefix):] if prompt.startswith(tower.strip_prefix) else prompt
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": task}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            theirs = processor(text=[text], images=[pixels[row]], return_tensors="pt")
            mine = torch.cat([before, torch.full((count,), model.config.image_token_id), ids[row][mask[row]]])
            same_ids = torch.equal(mine, theirs["input_ids"][0])
            per_image = patches.shape[0] // 2
            mine_patches = patches[row * per_image : (row + 1) * per_image].float().cpu()
            patch_gap = float((mine_patches - theirs["pixel_values"].float()).abs().max())
            same_grid = torch.equal(grid[row].cpu(), theirs["image_grid_thw"][0])
            print(f"sample {row}: tokens={mine.numel()} (image {count}) ids_equal={same_ids} grid_equal={same_grid} "
                  f"largest patch difference={patch_gap:.2e}")
            failed |= not (same_ids and same_grid and patch_gap < 1e-5)

        # 2. Layers, against the model's own forward pass.
        size = len(PROMPTS)
        full = torch.cat([before[None].expand(size, -1), torch.full((size, count), model.config.image_token_id), ids], 1)
        real = torch.cat([torch.ones(size, before.numel() + count, dtype=torch.bool), mask], dim=1)
        with torch.no_grad():
            reference = model(
                input_ids=full.to(device), pixel_values=patches.to(dtype), image_grid_thw=grid,
                attention_mask=real.long().to(device),
            ).last_hidden_state
            state = tower._sequence(image, model.language_model.embed_tokens(ids.to(device)), mask.to(device))
            structure = causal(int(state.tokens.shape[1]), torch.device(device))
            whole, _, _ = run_layers({"vlm": tower}, {"vlm": state}, structure, ())
            split, _, features = run_layers(
                {"vlm": tower}, {"vlm": state}, structure, (), keep_kv=True, capture={"vlm": tower.num_layers - 1}
            )
            last = model.language_model.norm(whole["vlm"])
        shown = real.to(device)
        scale = float(reference[shown].float().abs().max())
        gap_whole = float((last - reference)[shown].float().abs().max())
        gap_split = float((features["vlm"] - reference)[shown].float().abs().max())
        relative = float((last - reference)[shown].float().norm() / reference[shown].float().norm())
        print(f"last hidden state: largest value={scale:.3f} whole-layer difference={gap_whole:.3e} "
              f"split-layer difference={gap_split:.3e} relative L2={relative:.3e}")
        if dtype == torch.float32:
            failed |= not (gap_whole < args.tolerance * scale and gap_split < args.tolerance * scale)

        # 3. Time and memory of the tower alone.
        if device == "cuda":
            for batch in (1, 16):
                frames = torch.rand(batch, 3, args.height, args.width, device=device) * 2 - 1
                words, real_words = tower.encode_text([PROMPTS[0]] * batch)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                with torch.no_grad():
                    for _ in range(4):
                        start = time.perf_counter()
                        state = tower._sequence(frames, words, real_words)
                        run_layers({"vlm": tower}, {"vlm": state}, causal(int(state.tokens.shape[1]), torch.device(device)), ())
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)
                print(f"batch {batch}: tokens={state.tokens.shape[1]} forward={min(times[1:]) * 1000:.1f} ms "
                      f"peak memory={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        del tower, model
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nRESULT:", "FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
