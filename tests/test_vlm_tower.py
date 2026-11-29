"""The vision-language tower, and a VLA built from it, on the multi-tower core.

A tiny random Qwen3-VL and a tiny action tower. Needs PyTorch and transformers, but no GPU,
weights or data:

    python tests/test_vlm_tower.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_parity_mot as tiny  # noqa: E402  (also puts src on the path and stands in for peft)

from openxam.core.build import build_model  # noqa: E402
from openxam.core.driver import attention_structure, run_layers  # noqa: E402
from openxam.core.spec import ModelSpec  # noqa: E402
from openxam.trainer import EasyWAMTrainer  # noqa: E402
from openxam.towers.vlm import CAPTION_PREFIX, QWEN_TEMPLATE, Qwen3VLTower  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
WORDS = ["[UNK]", "[PAD]", *SPECIAL, "user", "assistant", "pick", "up", "the", "red", "block", "and", "put", "it",
         "in", "bowl", "open", "drawer"]
SHORT, LONG = "pick up the red block", "open the drawer and put the red block in the bowl"
LAYERS = 3
PIXEL = {"stream": "prompt", "type": "pixel", "target": "future_frames", "grid": 2, "patch": 2, "weight": 0.5,
         "predictor": {"dim": 16, "depth": 1, "heads": 2}}
# The action tower takes its depth and heads from the language tower; these are the rest.
ACTION_CONFIG = dict(hidden_dim=24, action_dim=tiny.ACTION_DIM, ffn_dim=48, freq_dim=16, num_heads=2,
                     attn_head_dim=24, num_layers=2, projector_hidden_dim=8)


def tiny_vlm(seed: int = 0):
    """A random Qwen3-VL of three layers with fewer key heads than query heads, and a word tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLModel

    words = Tokenizer(models.WordLevel({word: index for index, word in enumerate(WORDS)}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, unk_token="[UNK]", pad_token="[PAD]", additional_special_tokens=SPECIAL
    )
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
            rope_scaling={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
        ),
        vision_config=dict(
            depth=2, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3, patch_size=4,
            spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32, num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
        image_token_id=WORDS.index("<|image_pad|>"),
        vision_start_token_id=WORDS.index("<|vision_start|>"),
        vision_end_token_id=WORDS.index("<|vision_end|>"),
        video_token_id=1,
    )
    torch.manual_seed(seed)
    return Qwen3VLModel(config).eval(), tokenizer


def tower(trained: bool = False, seed: int = 0) -> Qwen3VLTower:
    return Qwen3VLTower(*tiny_vlm(seed), trained=trained)


def config(name: str = "vla_qwen3vl", *signals: dict, **changes) -> dict:
    raw = yaml.safe_load((ROOT / "configs" / "xam" / f"{name}.yaml").read_text())
    raw["losses"] = [*raw["losses"], *copy.deepcopy(signals)]
    for key, value in changes.items():
        section, _, entry = key.partition("__")
        if entry:
            raw[section][entry] = value
        else:
            raw[section] = value
    return raw


def built(raw: dict | None = None, seed: int = 0):
    """A model from a config, with the tiny language model standing in for the released one."""

    def load(path, *, stream, trained, device, torch_dtype, options=None):
        return Qwen3VLTower(*tiny_vlm(seed), stream=stream, trained=trained)

    torch.manual_seed(seed + 100)
    with mock.patch.dict("openxam.core.build.LANGUAGE_KINDS", {"qwen3_vl": load}):
        return build_model(
            ModelSpec.from_dict(raw or config()),
            backbone={"name": "qwen3_vl", "pretrained_path": "unused"},
            action_dit_config=ACTION_CONFIG,
            state_dim=tiny.STATE_DIM,
            projector_hidden_dim=8,
            device="cpu",
            torch_dtype=torch.float32,
        )


def trained_config(**changes) -> dict:
    return config(towers__vlm={"kind": "qwen3_vl", "train": "full"}, **changes)


def feature_config(layer: int = 1, **changes) -> dict:
    """An action tower of its own shape that cross-attends to one layer of the language tower."""
    return config(
        towers__action={"kind": "action_dit", "hidden_dim": 24, "init": "random", "train": "full",
                        "context": [{"from": "vlm", "layer": layer}]},
        reads__action=["action", "state"],
        reads__state=["action", "state"],
        **changes,
    )


def batch(prompts=(SHORT, LONG), seed: int = 1) -> dict:
    """Two samples with instructions of different length, and no text-encoder output."""
    sample = tiny.batch(seed)
    del sample["context"], sample["context_mask"]
    sample["prompt"] = list(prompts)
    return sample


def act(model, sample, rows=slice(None), seeds=(11, 12)) -> torch.Tensor:
    prompts = sample["prompt"][rows]
    return model.infer_action_batch(
        prompt=prompts,
        input_image=sample["video"][rows, :, 0],
        action_horizon=tiny.HORIZON,
        proprio=sample["proprio"][rows, 0],
        num_inference_steps=3,
        seed=list(seeds)[rows],
    )["action"]


def close(first: torch.Tensor, second: torch.Tensor, tolerance: float = 1e-5) -> bool:
    return bool((first - second).abs().max() <= tolerance)


def train(model, sample, seed: int = 7) -> tuple:
    """The loss, the logs, and the gradient of every parameter that got one, by name."""
    model.train()
    torch.manual_seed(seed)
    loss, logs = model.training_loss(sample)
    return loss, logs, tiny.gradients(model, loss)


# ---- the tower against the model it wraps ----


def reference(net: Qwen3VLTower, image: torch.Tensor, prompts) -> tuple:
    """The wrapped model's own forward pass on the same image and instructions."""
    ids, mask = net.instruction_ids(prompts)
    patches, grid = net.patches(image)
    count = int(grid[0, 1] * grid[0, 2]) // net.merge**2
    size, before = len(prompts), net.before_ids
    full = torch.cat([before[None].expand(size, -1), torch.full((size, count), net.model.config.image_token_id), ids], 1)
    real = torch.cat([torch.ones(size, before.numel() + count, dtype=torch.bool), mask], dim=1)
    with torch.no_grad():
        out = net.model(input_ids=full, pixel_values=patches, image_grid_thw=grid, attention_mask=real.long(), use_cache=True)
    positions, _ = net.model.get_rope_index(full, grid, attention_mask=real.long())
    return out, real, positions, (ids, mask)


def causal(net: Qwen3VLTower, state):
    spec = ModelSpec.from_dict(config())
    from openxam.core.plan import plan_train

    plan = plan_train(spec, "act")
    only_prompt = type(plan)(
        name="prompt", streams=("prompt",), rows={"prompt": plan.rows["prompt"]}, states={"prompt": "clean"},
        towers={"prompt": "vlm"},
    )
    return attention_structure(only_prompt, {"vlm": state}, torch.device("cpu"))


def test_layers_split_as_the_model_runs_them() -> None:
    net = tower()
    image = torch.rand(2, 3, 32, 32) * 2 - 1
    out, real, _, (ids, mask) = reference(net, image, [SHORT, LONG])
    with torch.no_grad():
        state = net._sequence(image, net.model.language_model.embed_tokens(ids), mask)
        segments, structure = causal(net, state)
        # Whole layers, as when the tower attends only to itself.
        whole, _, _ = run_layers({"vlm": net}, {"vlm": state}, structure, segments)
        # The two halves around a shared attention, keeping the keys and values.
        split, kept, features = run_layers(
            {"vlm": net}, {"vlm": state}, structure, segments, keep_kv=True, capture={"vlm": LAYERS - 1}
        )
    last = net.model.language_model.norm(whole["vlm"])
    assert real.sum() < real.numel()  # one row is padded
    assert close(last[real], out.last_hidden_state[real], 1e-6)
    assert close(split["vlm"][real], whole["vlm"][real], 1e-6)
    assert close(features["vlm"][real], out.last_hidden_state[real], 1e-6)  # read after the final norm
    # Keys and values equal the model's cache; each key head serves two query heads.
    for layer in range(LAYERS):
        keys, values = (item.view(2, -1, net.num_heads, net.head_dim).transpose(1, 2) for item in kept[layer])
        cached_keys, cached_values = out.past_key_values[layer][0], out.past_key_values[layer][1]
        shown = real[:, None, :, None].expand_as(cached_keys)
        assert close(keys[:, :: net.kv_repeat][shown], cached_keys[shown], 1e-6)
        assert close(keys[:, 1 :: net.kv_repeat][shown], cached_keys[shown], 1e-6)
        assert close(values[:, :: net.kv_repeat][shown], cached_values[shown], 1e-6)


def test_positions_follow_the_model() -> None:
    net = tower()
    image = torch.rand(2, 3, 32, 48) * 2 - 1  # not square: rows and columns differ
    _, real, positions, (ids, _) = reference(net, image, [SHORT, LONG])
    mine = net.positions(int(net.before_ids.numel()), (4, 6), ids.shape[1], torch.device("cpu")).expand(3, 2, -1)
    shown = real[None].expand_as(positions)
    assert torch.equal(mine[shown], positions[shown])


def test_patches_are_cut_as_the_image_processor_cuts_them() -> None:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    net = tower()
    processor = Qwen2VLImageProcessorFast(
        do_resize=False, patch_size=net.patch, merge_size=net.merge, temporal_patch_size=net.frames_per_patch,
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
    )
    images = torch.randint(0, 256, (2, 3, 32, 48), dtype=torch.uint8)
    theirs = processor(images=[image for image in images], return_tensors="pt")
    patches, grid = net.patches(images.float() / 255.0 * 2 - 1)
    assert torch.equal(grid, theirs["image_grid_thw"])
    assert close(patches, theirs["pixel_values"].reshape(patches.shape), 1e-6)


def test_the_prompt_layout_is_the_chat_template() -> None:
    """Needs the released tokenizer on disk; skipped without it."""
    path = ROOT / "checkpoints" / "Qwen3-VL-2B-Instruct"
    if not (path / "tokenizer.json").exists():
        print("    (skipped: no local Qwen3-VL-2B-Instruct)")
        return
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(path))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SHORT}]}]
    theirs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    assert theirs == QWEN_TEMPLATE.format(image="<|image_pad|>", instruction=SHORT)


def test_loading_from_disk_keeps_the_saved_weights() -> None:
    """The released files hold the generation model. Loaded as the bare model they would stay random."""
    from transformers import Qwen3VLForConditionalGeneration

    from openxam.towers.vlm import load_qwen3_vl

    body, tokenizer = tiny_vlm(seed=5)
    whole = Qwen3VLForConditionalGeneration(body.config)
    whole.model.load_state_dict(body.state_dict())
    with tempfile.TemporaryDirectory() as folder:
        whole.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        loaded = load_qwen3_vl(folder, stream="prompt", trained=False, device="cpu", torch_dtype=torch.float32)
    saved = body.state_dict()
    assert set(loaded.model.state_dict()) == set(saved)
    for name, value in loaded.model.state_dict().items():
        assert torch.equal(value, saved[name]), name
    assert loaded.image_mean.device == loaded.device


def test_the_caption_sentence_around_the_task_is_dropped() -> None:
    net = tower()
    plain, _ = net.instruction_ids([SHORT])
    wrapped, _ = net.instruction_ids([CAPTION_PREFIX + SHORT])
    assert torch.equal(plain, wrapped)


# ---- a VLA ----


def test_a_vla_trains_and_acts() -> None:
    model = built()
    assert model.text_tower == "vlm" and not model.uses_text_context
    action, language = model.towers["action"], model.towers["vlm"]
    assert (action.num_layers, action.num_heads, action.head_dim) == (LAYERS, 4, 8)  # the language tower's shape
    assert action.token_dim == 24 and language.token_dim == 32
    sample = batch()
    loss, logs, grads = train(model, sample)
    assert torch.isfinite(loss) and set(logs) == {"loss_action", "weighted_loss_action"}
    assert any(value.abs().sum() > 0 for name, value in grads.items() if "action" in name)
    assert act(model, sample).shape == (2, tiny.HORIZON, tiny.ACTION_DIM)


def test_a_frozen_language_tower_is_neither_trained_nor_saved() -> None:
    model = built()
    EasyWAMTrainer._apply_dit_only_train_mode(model)
    language = model.towers["vlm"]
    assert not any(parameter.requires_grad for parameter in language.parameters())
    assert not language.model.training and model.towers["action"].dit.training
    assert all(parameter.requires_grad for parameter in model.towers["action"].parameters())
    torch.manual_seed(0)
    loss, _ = model(batch())
    loss.backward()
    assert all(parameter.grad is None for parameter in language.parameters())
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "step.pt")
        model.save_checkpoint(path, step=1)
        saved = torch.load(path)
        assert saved["dit"] and not any(key.startswith("vlm.") for key in saved["dit"])
        other = built(seed=0)
        with torch.no_grad():
            for parameter in other.towers["action"].parameters():
                parameter.add_(0.5)
        other.load_checkpoint(path)
        sample = batch()
        assert torch.equal(act(model, sample), act(other, sample))


def test_a_trained_language_tower_is_trained_and_saved() -> None:
    model = built(trained_config())
    EasyWAMTrainer._apply_dit_only_train_mode(model)
    language = model.towers["vlm"]
    assert language.model.training and all(parameter.requires_grad for parameter in language.model.parameters())
    torch.manual_seed(0)
    loss, _ = model(batch())
    loss.backward()
    reached = [name for name, parameter in language.named_parameters() if parameter.grad is not None and parameter.grad.abs().sum() > 0]
    assert any("visual" in name for name in reached) and any("language_model.layers.0" in name for name in reached)
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "step.pt")
        model.save_checkpoint(path, step=1)
        assert any(key.startswith("vlm.") for key in torch.load(path)["dit"])


def test_padding_changes_nothing_for_a_sample() -> None:
    # Training: the second row has no action steps that count, so the loss is the first row's.
    for raw in (config(), feature_config()):
        model = built(raw)
        losses = []
        for prompts in ((SHORT, SHORT), (SHORT, LONG)):  # the long instruction pads the first row
            sample = batch(prompts)
            sample["action_is_pad"][1] = True
            losses.append(train(model, sample)[0])
        assert close(losses[0], losses[1], 1e-6), (losses, raw["reads"]["action"])
        # Acting: a sample gives the same actions alone and next to a longer instruction.
        sample = batch()
        together, alone = act(model, sample), act(model, sample, rows=slice(0, 1))
        assert close(together[:1], alone, 1e-5), raw["reads"]["action"]


def test_padding_would_matter_if_it_were_read() -> None:
    """The check above means something only if unmasked padding changes the result."""
    model = built()
    sample = batch()
    together = act(model, sample)
    with mock.patch("openxam.core.model.key_validity", return_value=None):
        unmasked = act(model, sample)
    assert not close(together[:1], unmasked[:1], 1e-5)


def test_the_language_tower_runs_once_when_acting() -> None:
    model = built()
    language = model.towers["vlm"]
    calls = []
    original = language.qkv
    language.qkv = lambda layer, x, state: calls.append(layer) or original(layer, x, state)
    act(model, batch())  # three denoising steps
    assert calls == list(range(LAYERS))


def test_cutting_the_read_of_the_prompt() -> None:
    cut = trained_config(reads__action=[{"from": "prompt", "grad": False}, "action", "state"],
                         reads__state=[{"from": "prompt", "grad": False}, "action", "state"])
    plain, held = built(trained_config()), built(cut)
    sample = batch()
    first, _, plain_grads = train(plain, sample)
    second, _, held_grads = train(held, sample)
    assert close(first, second, 1e-6)  # the values are the same
    assert any("vlm" in name and value.abs().sum() > 0 for name, value in plain_grads.items())
    assert not any("vlm" in name and value.abs().sum() > 0 for name, value in held_grads.items())
    assert any("action" in name and value.abs().sum() > 0 for name, value in held_grads.items())
    assert close(act(plain, sample), act(held, sample), 1e-6)  # and acting ignores the cut


def test_reading_one_layer_of_the_language_tower() -> None:
    model = built(feature_config(layer=1))
    action, language = model.towers["action"], model.towers["vlm"]
    assert (action.num_layers, action.num_heads, action.head_dim) == (2, 2, 24)  # its own shape
    assert action.feature_projector.in_features == language.token_dim
    sample = batch()
    loss, logs, grads = train(model, sample)
    assert torch.isfinite(loss) and "loss_action" in logs
    assert any("video_context_projector" in name and value.abs().sum() > 0 for name, value in grads.items())
    calls = []
    original = language.run_block
    language.run_block = lambda layer, x, mask, state: calls.append(layer) or original(layer, x, mask, state)
    assert act(model, sample).shape == (2, tiny.HORIZON, tiny.ACTION_DIM)
    assert calls == [0, 1]  # once, and no further than the layer that is read


# ---- a future signal on the language tower's tokens ----


def test_a_signal_on_the_prompt_trains_the_language_tower() -> None:
    model = built(trained_config(losses=[{"stream": "action", "type": "flow"}, PIXEL]))
    sample = batch()
    loss, logs, grads = train(model, sample)
    assert {"loss_action", "loss_pixel_prompt"} <= set(logs) and torch.isfinite(loss)
    # A sample without actions still trains the tower through the signal.
    sample["has_action"] = torch.tensor([False, False])
    _, logs, grads = train(model, sample)
    assert float(logs["loss_action"]) == 0.0
    assert any("vlm" in name and value.abs().sum() > 0 for name, value in grads.items())


def test_a_signal_does_not_read_padding() -> None:
    model = built(trained_config(losses=[{"stream": "action", "type": "flow"}, PIXEL]))
    values = []
    for prompts in ((SHORT, SHORT), (SHORT, LONG)):
        sample = batch(prompts)
        sample["image_is_pad"] = torch.zeros(2, tiny.FRAMES, dtype=torch.bool)
        sample["image_is_pad"][1] = True  # the signal loss is the first row's
        values.append(train(model, sample)[1]["loss_pixel_prompt"])
    assert close(values[0], values[1], 1e-6), values


def test_a_signal_changes_nothing_when_acting() -> None:
    plain = built(trained_config())
    signal = built(trained_config(losses=[{"stream": "action", "type": "flow"}, PIXEL]))
    signal.dit.load_state_dict(plain.dit.state_dict())
    sample = batch()
    assert torch.equal(act(plain, sample), act(signal, sample))


def test_the_configs_to_compare_differ_in_one_place_each() -> None:
    alone, jam, frozen = config("action_only_qwen3vl"), config("jam_qwen3vl"), config("vla_qwen3vl")
    # JAM is the action-only model plus one loss, which is the one JAM on Wan2.2 has, read from the prompt.
    assert {key: value for key, value in jam.items() if key != "losses"} == {
        key: value for key, value in alone.items() if key != "losses"
    }
    assert jam["losses"][:-1] == alone["losses"] and jam["losses"][-1]["type"] == "feature"
    wan = yaml.safe_load((ROOT / "configs" / "xam" / "jam_wan22.yaml").read_text())["losses"][-1]
    assert {**jam["losses"][-1], "stream": "obs"} == wan
    # The frozen VLA is the action-only model with the language tower frozen.
    assert alone["towers"]["vlm"] == {"kind": "qwen3_vl", "train": "full", "lr_scale": 0.1}
    assert frozen["towers"]["vlm"] == {"kind": "qwen3_vl", "train": "frozen"}
    for key in ("streams", "reads", "train", "infer"):
        assert alone[key] == frozen[key], key
    assert alone["towers"]["action"] == frozen["towers"]["action"]


def test_signal_arms_are_the_baseline_plus_the_loss_of_the_video_arm() -> None:
    """Each arm, where present, differs from `action_only_qwen3vl` in one loss: the video arm's, read from the prompt."""
    alone = config("action_only_qwen3vl")
    for path in sorted((ROOT / "configs" / "xam").glob("signal_*_qwen3vl.yaml")):
        arm = yaml.safe_load(path.read_text())
        assert {key: value for key, value in arm.items() if key != "losses"} == {
            key: value for key, value in alone.items() if key != "losses"
        }, path.name
        assert arm["losses"][:-1] == alone["losses"], path.name
        video = yaml.safe_load((path.parent / path.name.replace("_qwen3vl", "_wan22")).read_text())["losses"][-1]
        assert {**arm["losses"][-1], "stream": "obs"} == video, path.name
        assert ModelSpec.from_dict(arm).check() == [], path.name


def test_the_released_configs_build() -> None:
    for name in ("vla_qwen3vl", "jam_qwen3vl", "action_only_qwen3vl", "vla_layer_qwen3vl"):
        raw = config(name)
        raw["losses"] = [loss if loss["type"] == "flow" else PIXEL for loss in raw["losses"]]  # no encoder on disk
        for read in raw["towers"]["action"].get("context", []):
            read["layer"] = min(read["layer"], LAYERS - 1)  # the tiny language model is three layers deep
        model = built(raw)
        assert torch.isfinite(train(model, batch())[0])


# ---- the trainer ----


class TinyDataset(torch.utils.data.Dataset):
    """Samples as the dataset gives them to a language model: the instruction, and no text-encoder output."""

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict:
        generator = torch.Generator().manual_seed(index)
        return {
            "video": torch.rand(3, tiny.FRAMES, 32, 32, generator=generator) * 2 - 1,
            "prompt": CAPTION_PREFIX + (SHORT if index % 2 else LONG),
            "proprio": torch.randn(1, tiny.STATE_DIM, generator=generator),
            "action": torch.randn(tiny.HORIZON, tiny.ACTION_DIM, generator=generator),
            "action_is_pad": torch.zeros(tiny.HORIZON, dtype=torch.bool),
        }


def test_the_trainer_trains_and_saves_a_vla() -> None:
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    import test_trainer_smoke as smoke

    for raw, trained_tower in ((config(), False), (trained_config(), True)):
        AcceleratorState._reset_state(reset_partial_state=True)
        model = built(raw)
        language = {name: value.clone() for name, value in model.towers["vlm"].model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            accelerator = Accelerator(cpu=True, mixed_precision="no", step_scheduler_with_optimizer=False)
            trainer = EasyWAMTrainer(model, TinyDataset(), None, cfg=smoke.settings(folder, steps=2), accelerator=accelerator)
            trainer.train()
            accelerator.end_training()
            net = accelerator.unwrap_model(trainer.model)
            moved = [name for name, value in net.towers["vlm"].model.state_dict().items() if not torch.equal(value, language[name])]
            assert bool(moved) == trained_tower, (trained_tower, len(moved))
            fresh, sample = built(raw), batch()
            assert not torch.equal(act(fresh, sample), act(net, sample))
            fresh.load_checkpoint(str(sorted(Path(folder).rglob("*.pt"))[-1]))
            assert torch.equal(act(fresh, sample), act(net, sample))


def test_a_tower_can_train_at_its_own_learning_rate() -> None:
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    import test_trainer_smoke as smoke

    slow = {"kind": "qwen3_vl", "train": "full", "lr_scale": 0.1}
    codes = lambda raw: [problem.code for problem in ModelSpec.from_dict(raw).check()]  # noqa: E731
    assert codes(config(towers__vlm=slow)) == []
    assert "format" in codes(config(towers__vlm={**slow, "lr_scale": 0}))
    assert "format" in codes(config(towers__vlm={**slow, "train": "frozen"}))  # nothing to scale

    plain, model = built(trained_config()), built(config(towers__vlm=slow))
    assert plain.learning_rate_scales() == {}
    language = {id(parameter) for parameter in model.towers["vlm"].parameters()}
    assert set(model.learning_rate_scales()) == language and set(model.learning_rate_scales().values()) == {0.1}

    AcceleratorState._reset_state(reset_partial_state=True)
    with tempfile.TemporaryDirectory() as folder:
        accelerator = Accelerator(cpu=True, mixed_precision="no", step_scheduler_with_optimizer=False)
        trainer = EasyWAMTrainer(model, TinyDataset(), None, cfg=smoke.settings(folder, steps=4), accelerator=accelerator)
        first, second = trainer.optimizer.param_groups
        assert {id(parameter) for parameter in second["params"]} == language
        assert not {id(parameter) for parameter in first["params"]} & language
        assert abs(second["lr"] / first["lr"] - 0.1) < 1e-9 and abs(first["initial_lr"] - 1e-3) < 1e-12
        trainer.train()
        accelerator.end_training()
        first, second = trainer.optimizer.param_groups
        assert first["lr"] < 1e-3 and abs(second["lr"] / first["lr"] - 0.1) < 1e-9  # both decay together


if __name__ == "__main__":
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            check()
            print(f"ok  {name}")
