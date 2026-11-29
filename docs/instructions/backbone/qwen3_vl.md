# Qwen3-VL-2B Backbone

[中文](qwen3_vl_zh.md) | [Backbone index](README.md) | [Design note](../../design/multi_tower_core.md#11-the-vision-language-tower) | [Back to project README](../../../README.md)

Qwen3-VL-2B is the vision-language backbone of the multi-tower core: a language tower that reads the current frame and the instruction, and an action tower that reads the language tower. It runs through the `libero_xam_*_qwen3vl` tasks. The default paths live in `configs/model/backbone/qwen3_vl.yaml`.

## Prepare model weights

```bash
mkdir -p checkpoints
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct \
  --local-dir checkpoints/Qwen3-VL-2B-Instruct
```

Nothing else is needed. The action tower starts from random weights, so there is no ActionDiT file to generate, and the language tower reads the instruction itself, so there are no text embeddings to precompute.

## Choose a model

| Task | Language tower | How the action tower reads it | Extra loss |
| --- | --- | --- | --- |
| `libero_xam_vla_qwen3vl` | frozen | shares attention with it at every layer (π0 style) | |
| `libero_xam_vla_layer_qwen3vl` | frozen | cross-attends to its layer 11 (GR00T style) | |
| `libero_xam_action_only_qwen3vl` | trained at a tenth of the learning rate | shares attention at every layer | |
| `libero_xam_jam_qwen3vl` | trained at a tenth of the learning rate | shares attention at every layer | features of a future frame, predicted from the prompt tokens |

The model files are `configs/xam/<name>.yaml`. Three settings there matter most:

- `towers.vlm.train`: `frozen` or `full`. A frozen language tower is not trained and not written into checkpoints.
- `towers.vlm.lr_scale`: the language tower's learning rate as a multiple of the run's. It needs `lr_scheduler_type: cosine` when training with DeepSpeed.
- `towers.action.context: [{from: vlm, layer: k}]`: read one layer through cross-attention instead of sharing attention. Layers count from zero, and 27 is the last.

To compare a future signal on this backbone, compare with `action_only_qwen3vl`, which trains the language tower the same way. A signal on a frozen tower trains only its own predictor. Every signal of [the signal guide](../config/signals.md) can be placed on the `prompt` stream.

## Train

```bash
# One GPU, for a short check
python scripts/train.py task=libero_xam_vla_qwen3vl max_steps=40

# Several GPUs
NPROC_PER_NODE=4 bash scripts/train_zero1.sh task=libero_xam_action_only_qwen3vl
```

The tasks set `data.train.text_embedding_cache_dir: null`, so samples carry the instruction as text and no text-encoder output. They also set `eval_every: 0`: evaluation during training generates the future video, which these models do not do.

## Evaluate

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_xam_vla_qwen3vl \
  ckpt=<path/to/checkpoint.pt>
```

The evaluators need no change: the model's `encode_prompt` returns the embeddings of the instruction tokens, which they cache per prompt as they cache a text encoder's output.

## What the tower does with its inputs

- **Image.** The frame the video backbones get: two cameras side by side at 224 × 448. It is cut into 16-pixel patches at that size, which Qwen3-VL merges two by two into 98 tokens. Both sides must be multiples of 32.
- **Instruction.** The task, placed in Qwen's chat layout after the image. The sentence that datasets and evaluators put around the task for video models is dropped.
- **Padding.** Instructions in a batch differ in length. Shorter ones are padded on the right, and nothing reads the padded tokens.

## Check an installation

```bash
python tests/test_vlm_tower.py            # CPU, a tiny random model, no weights
python tests/gpu/check_qwen3vl.py         # the released weights against the tower, one GPU
```

The second compares the tower with the released model and processor: token ids, patches, and the last hidden state in float32 and bfloat16.

## Loading the weights

The released files hold the generation model, whose weights sit under `model.`. Loaded as the bare `Qwen3VLModel`, no name matches and every weight stays random, with a warning only. `load_qwen3_vl` loads the generation model, keeps its body, and raises if any weight was left unset.
