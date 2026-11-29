# OpenXAM

**An open platform for X-Action Models: compare VLAs and WAMs by changing one thing at a time.**

[中文](README_zh.md)

Vision-language-action models (VLAs) and world-action models (WAMs) differ mainly in what information reaches the action generator: a VLM's knowledge, a video model's sense of dynamics, a written plan, optical flow, touch. OpenXAM treats that X as a setting. A model is a config file, and the things that published systems change all at once are separate fields of it: the backbone, what the model predicts about the future, whether that prediction is used at test time, and how much of the data has actions. The goal is one codebase where a lab can fine-tune, run and evaluate these models on a modest GPU budget, starting from public pretrained weights, and report the results as one table that others can add a row to.

![One model and its five choices: backbone, action readout, what the future is, future as a loss, future at inference](docs/figures/architecture.png)

> **Status: early.** The code started from [EasyWAM](https://github.com/OpenMOSS/EasyWAM) at commit `d7c7c5a`. The models listed under [What is here today](#what-is-here-today) are EasyWAM's and have not been rerun here yet. The multi-tower core that makes X configurable is in `src/openxam/core`: configs compile, and all five EasyWAM structures (MoT, MoT-Joint, MoT-IDM, Unified and Hidden) match the EasyWAM classes exactly on small random models, including checkpoints and the trainer. Use `task=libero_xam_<structure>_wan22` to run one, with `fastwam`, `mot_joint`, `mot_idm`, `unified` or `hidden`. MoT also matches its EasyWAM class with EasyWAM's released LIBERO weights on a GPU and runs in the LIBERO evaluator; the other four have not been tried with real weights yet. Future signals run in CPU tests and have trained for a few steps on real weights on a GPU; action-free video runs in CPU tests only. The vision-language tower (Qwen3-VL-2B) matches the released model on a GPU; its configs train on real weights, and a short checkpoint of one went through the LIBERO evaluator. Neither the signals nor the vision-language models have a full training run yet. Benchmark experiments are starting; [Status](#status) shows who runs what.

## Five choices

[StarVLA](https://github.com/starVLA/starVLA) makes two choices interchangeable: the backbone, and how the actions are read out of it. In its code as of November 2026, every framework is trained on the action chunk, optionally with a vision-language loss on image-text data, and none predicts a future quantity. OpenXAM keeps these two choices and adds three about the future.

| | Choice | Options | Field of the config |
| :---: | --- | --- | --- |
| A | Backbone | Video model (Wan2.2) or vision-language model (Qwen3-VL-2B) | `towers` |
| B | Action readout | Layer by layer, or the features of one layer | `reads`, or `context` of the action tower |
| 1 | What the future is | Video latents, features of a frozen encoder, pixels. More are planned | `type` of a loss, or a `future` stream |
| 2 | Future as a loss | A head regresses it, or the backbone denoises it | `losses` |
| 3 | Future at inference | Left out, denoised with the action, or denoised first | `infer` |

One more setting belongs to the data instead of the model: the share of demonstrations that keep their actions (`action_label_fraction`). The others train as action-free video.

A future signal reaches the backbone only through the tokens of one stream, and the action readout reaches it the same way. This is why A and B can change without touching 1 to 3, and the other way round. Two checks run on the config before any GPU time:

- **A prediction must not read its own target.** A signal is refused if its stream can reach, through the read table, a stream that holds the future frames.
- **Action-free samples need a future that does not read the action.** A structure is refused for such samples if a loss that still trains on them can see the action stream.

## Where the future sits

With backbone and action readout fixed, the future can take five roles. Dashed parts exist in training only.

![Five roles of the future: none, regressed, generated then dropped, generated with the action, generated first](docs/figures/future_roles.png)

| Role | Config in `configs/xam/` | State |
| --- | --- | --- |
| (a) No future | `vla_qwen3vl`, `vla_layer_qwen3vl` and `action_only_qwen3vl` on the vision-language backbone; `action_only_wan22` on the video backbone | All train on real weights on a GPU. No full run yet |
| (b) Regress it | `jam_qwen3vl` and `jam_wan22`; `fastwam_future_wan22` adds (b) to (c) | The first two train on real weights on a GPU. No full run yet |
| (c) Generate it, then drop it | `fastwam_wan22` | Matches EasyWAM, also with released weights on a GPU |
| (d) Generate it with the action | `mot_joint_wan22` | Matches EasyWAM on small random models |
| (e) Generate it first | `mot_idm_wan22` | Matches EasyWAM on small random models |

What the future is and where it sits are meant to be independent. They are not yet:

| What the future is | (b) Regress | (c) Generate, then drop | (d), (e) Use at inference |
| --- | :---: | :---: | :---: |
| Video latents of the Wan backbone | not needed | ✅ | ✅ |
| Features of a frozen encoder, such as DINOv2 or SigLIP | ✅ | 📋 | 📋 |
| Pixels | ✅ | 📋 | 📋 |
| Depth, optical flow, point tracks, latent actions, text | 📋 | 📋 | 📋 |

The planned cells in the last two columns need a future of any kind to be a stream of its own that is denoised, so that the action can read it. Today only the video latents of the Wan tower are such a stream.

## A model is a config

| Term | Name in the config | Meaning |
| --- | --- | --- |
| Tower | `towers` | A group of parameters with its pretrained weights, such as VLM, video and action |
| Stream | `streams` | One kind of token, such as the current frame, future video, actions or robot state |
| Read table | `reads` | Which streams each stream may read, and whether training signal flows back through that read |
| Noise plan | `train`, `infer` | Whether each stream is clean, noisy or absent, in training and in each inference program |
| Losses | `losses` | What is supervised: actions, future video, future features and so on |

This is `configs/xam/fastwam_future_wan22.yaml`: FastWAM with one future signal. The comments mark the five choices.

```yaml
towers:                                           # A  backbone
  video:  {kind: wan22, train: full, context: [text], noise_first_frame: true}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}    # 1  the future as video latents
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:                                            # B  action readout: who reads whom, layer by layer
  obs:    [obs]
  future: [obs, future]
  action: [obs, action, state]                    #    this action never reads the future
  state:  [obs, action, state]

train:
  - {name: joint, noisy: [future, action]}

infer:                                            # 3  future at inference
  act:                                            #    left out
    - {denoise: [action], absent: [future], steps: 10}
  act_and_imagine:                                #    also generated, to look at
    - {denoise: [future, action], steps: 10}

losses:                                           # 2  future as a loss
  - {stream: action, type: flow, weight: 1.0}
  - {stream: future, type: flow, weight: 1.0}     #    the backbone denoises it
  - stream: obs                                   #    a head regresses it from the current frame
    type: feature                                 # 1  the future as features of a frozen encoder
    name: future_dino
    target: future_frames
    frames: [-1]                                  #    the last frame of the clip
    encoder: ./checkpoints/dinov2-small
    grid: 4
    metric: cosine
    weight: 0.5
    training_only: true
```

Let the action read the future (`action: [obs, future, action, state]`, the same for `state`) and keep only `act_and_imagine`, and this becomes role (d), `mot_joint_wan22`. Known models are entries of the same kind:

| Model | Towers | Read table | At inference | Extra loss |
| --- | --- | --- | --- | --- |
| π0-style VLA | VLM, action | Action reads VLM | Denoise action only | None |
| JAM | Backbone, action | Action reads backbone | Denoise action only | Future features, head dropped after training |
| FastWAM | Video, action | Action reads the current frame only | Denoise action only | Future video |
| OpenWAM-α | Video, action | Action and future video read each other | Denoise both in step | Future video |
| AW-0 | Code, video, action | Video reads code; action reads code and video | Denoise all three | Future video, code |
| Forward dynamics | Video, action | Future video reads action | Action is clean, denoise video | Future video |

The [design note](docs/design/multi_tower_core.md) has a complete config for each of these, and the [signal guide](docs/instructions/config/signals.md) lists the options of a future signal.

## What is here today

Everything in this list comes from EasyWAM and has not been rerun in this repository. EasyWAM's own numbers are in [docs/results/result.md](docs/results/result.md).

- **Architectures:** Unified, MoT, MoT-Joint, MoT-IDM and Hidden, each with full fine-tuning and LoRA.
- **Backbones:** Wan2.2-TI2V-5B, Cosmos-Predict2.5-2B and FLUX.2 Klein-4B.
- **Benchmarks:** LIBERO, LIBERO-Plus, LIBERO-Pro, RoboTwin, RoboDojo, RoboCasa365 and VLABench.

Added on the multi-tower core, on Wan2.2:

- **The five structures as configs**, `configs/xam/*_wan22.yaml`.
- **Future signals:** features of a frozen vision encoder or pixels of later frames, predicted by learned queries from any stream that cannot see them.
- **Action-free video:** demonstrations without actions train the video loss and the signals.
- **A vision-language backbone:** Qwen3-VL-2B as a tower, read by the action tower through shared attention or one layer, `configs/xam/*_qwen3vl.yaml`.

## Status

Owners keep their rows current. The [experiment plan](docs/experiments.md) explains how runs are named, stored and reported.

✅ done · 🏃 running · 🛠 in development · 📋 planned · ⏸ later round

### Development

| Item | Status | Owner | Notes |
| --- | :---: | --- | --- |
| Configs for towers, read table, noise plan and losses, checked before any GPU time | ✅ | Shiftmichael | |
| Multi-tower core running the five EasyWAM structures on Wan2.2 | ✅ | Shiftmichael | Matches the EasyWAM classes on small models. MoT also matches bit for bit with EasyWAM's released LIBERO weights on a GPU (`tests/gpu/`); see [the design note](docs/design/multi_tower_core.md) |
| New-core tasks for RoboTwin, RoboDojo, RoboCasa365 and VLABench | 🛠 | jackwiencek | These benchmarks use the `*_easywam_*` tasks for now |
| Cosmos-Predict2.5 and LoRA on the new core | 📋 | | Untested; FLUX.2 stays on the EasyWAM classes |
| VLM tower and a VLA path | ✅ | kongwanbianjinyu | Qwen3-VL-2B as a tower. Its layers match the released model exactly on a GPU (`tests/gpu/check_qwen3vl.py`). Four configs train on real weights, and a short checkpoint of one went through the LIBERO evaluator; no full run yet. See [the guide](docs/instructions/backbone/qwen3_vl.md) |
| Given-action video prediction | 📋 | | |
| More sources: subgoal images, text or code plans | 📋 | | Future features are a signal, below |
| Diagnostics: action following, cutting a read at test time | 📋 | | |
| Future signals: features or pixels of later frames, predicted from any stream that cannot see them | ✅ | kongwanbianjinyu | Runs on small models in `tests/test_signals.py`; not run with real weights yet. See [the guide](docs/instructions/config/signals.md) |
| Action-free video: demonstrations without actions train the video loss and the signals | ✅ | kongwanbianjinyu | Same; the dataset options have not run on real data |
| A future of any kind as a stream of its own, so that the action can read it at inference | 📋 | | Today only the video latents of the Wan tower are; features and pixels are losses only |
| More targets: depth, optical flow, point tracks, latent actions, text | 📋 | | One class each, see [the guide](docs/instructions/config/signals.md#add-a-target) |

### Experiments

Round 1 uses Wan2.2-TI2V-5B with full fine-tuning. A running cell links to its issue; a done cell shows the score.

| Benchmark | Owner | MoT | MoT-Joint | MoT-IDM | Unified | Hidden |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| LIBERO, released weights | | 📋 | 📋 | 📋 | 📋 | 📋 |
| LIBERO, trained here | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| LIBERO-Plus, released weights | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| LIBERO-Pro, released weights | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| RoboTwin 2.0 | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| RoboDojo | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| RoboCasa365 | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |
| VLABench | | 📋 | ⏸ | ⏸ | ⏸ | ⏸ |

## Quick start

```bash
conda create -n openxam python=3.10 -y
conda activate openxam
pip install -U pip
pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Prepare a [backbone](docs/instructions/backbone/README.md) and [training data](docs/instructions/data/README.md), then:

```bash
python scripts/precompute_text_embeds.py task=libero_easywam_mot_wan22
NPROC_PER_NODE=8 bash scripts/train_zero1.sh task=libero_easywam_mot_wan22
python experiments/libero/run_libero_manager.py task=libero_easywam_mot_wan22 ckpt=<path/to/checkpoint.pt>
```

Task and class names keep the `easywam` prefix until the new core replaces them. The same model on the new core, then with a future signal, then with the actions of 20% of the demonstrations:

```bash
python scripts/train.py task=libero_xam_fastwam_wan22
python scripts/train.py task=libero_xam_fastwam_future_wan22
python scripts/train.py task=libero_xam_fastwam_future_wan22 data.train.action_label_fraction=0.2
```

The last two have run only in the CPU tests so far.

Tests that need neither a GPU nor a simulator:

```bash
python tests/test_package_imports.py
python tests/test_core_spec.py
python tests/test_core_plan.py
python tests/test_parity_mot.py         # needs PyTorch
python tests/test_parity_structures.py  # needs PyTorch
python tests/test_trainer_smoke.py      # needs PyTorch and Accelerate
python tests/test_hydra_configs.py      # needs Hydra
python tests/test_signals.py            # needs PyTorch
```

## Documentation

| Section | English | 中文 |
| --- | --- | --- |
| Backbones | [Index](docs/instructions/backbone/README.md) | [索引](docs/instructions/backbone/README_zh.md) |
| Training data | [Index](docs/instructions/data/README.md) | [索引](docs/instructions/data/README_zh.md) |
| Benchmarks | [Index](docs/instructions/benchmark/README.md) | [索引](docs/instructions/benchmark/README_zh.md) |
| Configuration | [Index](docs/instructions/config/README.md) | [索引](docs/instructions/config/README_zh.md) |
| Future signals and action-free video | [Guide](docs/instructions/config/signals.md) | [说明](docs/instructions/config/signals_zh.md) |
| Design of the multi-tower core | [Note](docs/design/multi_tower_core.md) | [草案](docs/design/multi_tower_core_zh.md) |
| Experiment plan | [Plan](docs/experiments.md) | [计划](docs/experiments_zh.md) |

The two figures above are drawn by `docs/figures/make_figures.py`. They state what runs today, so redraw them when that changes.

## Repository layout

```text
OpenXAM/
├── configs/        # Data, model, task and training configs
├── docs/           # Guides, design note and figures, plus EasyWAM's results and blog
├── experiments/    # Benchmark evaluators
├── scripts/        # Training and preprocessing entry points
├── src/openxam/    # Core, towers, signals, models, data pipeline, runtime and trainer
└── tests/          # Tests that run on CPU
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License and credits

OpenXAM is released under the [MIT License](LICENSE). It starts from [EasyWAM](https://github.com/OpenMOSS/EasyWAM) by OpenMOSS, imported once at commit `d7c7c5a`; OpenXAM does not follow EasyWAM as an upstream. Code origins and their licenses are listed in [NOTICE.md](NOTICE.md). Model weights are not part of this repository and carry their own licenses.
