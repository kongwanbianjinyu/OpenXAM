<p align="center">
  <img src="docs/figures/openxam_banner.svg" alt="OpenXAM: one codebase to build and compare X-Action robot models" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ba0c2f"></a>
  <a href="#quick-start-install-train-evaluate"><img alt="Quick start" src="https://img.shields.io/badge/quick%20start-install%20%C2%B7%20train%20%C2%B7%20evaluate-2b2f33"></a>
  <a href="docs/README.md"><img alt="Docs" src="https://img.shields.io/badge/docs-guides-5b6670"></a>
</p>

# OpenXAM

**An open platform for X-Action Models.** X is the representation of the future world that a policy predicts along with the action: nothing at all (a VLA), future video (a WAM), features, geometry or motion. OpenXAM makes X, and how it is produced and used, a setting in a config file, so that two models can differ in one choice only.

<p align="center">
  <img src="docs/figures/openxam_framework.svg" alt="The OpenXAM framework: the backbone on the left predicts X, shown as a large box in the middle holding the choices of X; the action expert on the right reads the backbone and, optionally, X" width="100%">
</p>

<p align="center"><sub>Every model is a backbone, a choice of X, and an action expert. Each colour is one kind of X; dashed chips are planned.</sub></p>

## Quick start: install, train, evaluate

```bash
conda create -n openxam python=3.10 -y
conda activate openxam
pip install -U pip
pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Prepare a [backbone](docs/instructions/backbone/README.md) and the [training data](docs/instructions/data/README.md). Then train and evaluate one model on LIBERO; a task combines a spec, a dataset and training settings:

```bash
# Wan2.2 models read the instruction through a cached text encoder; the Qwen3-VL models do not need this step
python scripts/precompute_text_embeds.py task=libero_xam_action_only_wan22

# 4 GPUs x 16 samples x 2 accumulated steps = 128 samples per optimizer step
NPROC_PER_NODE=4 bash scripts/train_zero1.sh task=libero_xam_action_only_wan22 seed=0 batch_size=16 gradient_accumulation_steps=2

python experiments/libero/run_libero_manager.py task=libero_xam_action_only_wan22 \
    ckpt=<path/to/checkpoint.pt> EVALUATION.dataset_stats_path=<path/to/dataset_stats.json>
```

Tasks follow the specs: `libero_xam_<spec>`, for example `libero_xam_fastwam_wan22`, `libero_xam_jam_qwen3vl` or `libero_xam_signal_depth_wan22`. The recipe behind the numbers above is 20,000 steps at 128 samples per step, learning rate 1e-4 (the VLM tower at 1e-5), cosine schedule, bf16, colour jitter on the frames, an action chunk of 32 steps and 10 denoising steps. The Qwen3-VL models fit two 40 GB GPUs with `model.backbone.use_gradient_checkpointing=true`. Other benchmarks are in the [benchmark guides](docs/instructions/benchmark/README.md).

Tests that need neither a GPU nor a simulator:

```bash
python -m pytest tests/test_core_spec.py tests/test_core_plan.py tests/test_hydra_configs.py      # the specs
python -m pytest tests/test_parity_mot.py tests/test_parity_structures.py                        # same numbers as the EasyWAM classes
python -m pytest tests/test_signals.py tests/test_vlm_tower.py tests/test_video_augmentation.py  # world losses, the VLM tower, augmentation
python -m pytest tests/test_trainer_smoke.py tests/test_package_imports.py
```

**Checkpoints.** Trained checkpoints are planned for release on Hugging Face; none are published yet.

## Why

Three things about robot policies with a pretrained backbone are still unclear, because published systems change the backbone, the action head, the auxiliary loss and the data all at once:

- **Which structural choices matter.** A gain cannot be attributed to one of several changes made together.
- **A vision-language model or a video-generation model as the backbone.** VLA papers and WAM papers each report their own baselines; there is no comparison at equal data, budget and action head.
- **What to predict about the future, and whether to use it at test time.** Pixels, features, geometry and motion have each been reported as the best, and reports disagree on whether the future is needed at inference or only as a training loss.

OpenXAM puts these choices into one design space, builds every model from the same parts in one codebase, and changes one choice at a time with the same data, budget and evaluation. Before the platform is used to answer the questions, published methods are reproduced in it.

## The design space

| | Choice | Options | Where it is in a spec |
| :---: | --- | --- | --- |
| A | Backbone | A vision-language model (Qwen3-VL-2B) or a video model (Wan2.2-TI2V-5B); trained or frozen | `towers` |
| B | Action reads the backbone | Shared attention at every layer; cross-attention to one layer; cross-attention to every layer 📋 | `reads`, or `context` of the action tower |
| 1 | World representation | None, pixels, 2D semantics, 3D geometry, dynamics | `type` of a loss, or the data of a stream |
| 2 | World tokens | No tokens (a head on the current-frame tokens); query tokens 📋; noisy tokens | `streams`, `train` |
| 3 | Held by | The backbone; an expert of its own 📋 | `tower` of the stream |
| 4 | At inference | Dropped; read after one pass 📋; read and iterated | `infer` |

📋 marks an option that is not built yet. Whether the world stream is regressed or denoised follows from choice 2 (noisy tokens are denoised), and whether the action reads it follows from choice 4 (it reads what is kept).

Published methods are settings of these choices:

<details>
<summary><b>Ten published methods as settings of the design space</b> (click to open)</summary>

| Method | A | B | World stream (1 to 4) | Spec in `configs/xam/` | State |
| --- | --- | --- | --- | --- | --- |
| [π0](https://arxiv.org/abs/2410.24164)-style VLA ([figure](docs/figures/method_pi.svg)) | VLM | Shared attention | None | `vla_qwen3vl` (frozen), `action_only_qwen3vl` | Trained and evaluated |
| [GR00T](https://arxiv.org/abs/2503.14734)-style VLA ([figure](docs/figures/method_groot.svg)) | VLM | Cross-attention, one layer | None | `vla_layer_qwen3vl` | Trained and evaluated |
| Action-only on a video model | Video | Shared attention | None | `action_only_wan22` | Trained and evaluated |
| [JAM](https://arxiv.org/abs/2610.37219)-style regression ([figure](docs/figures/method_jam.svg)) | Either | Shared attention | Features, depth or flow; a head; dropped | `jam_*`, `signal_depth_*`, `signal_flow_*` | Trained and evaluated with our recipe; JAM's own recipe is in progress |
| [Fast-WAM](https://arxiv.org/abs/2603.16666) ([figure](docs/figures/method_fastwam.svg)) | Video | Shared attention | Pixels; noisy tokens in the backbone; dropped | `fastwam_wan22` | **Reproduced**, see below |
| Joint WAM, as in [EasyWAM](https://github.com/OpenMOSS/EasyWAM) ([figure](docs/figures/method_wam.svg)) | Video | Shared attention | Pixels; noisy tokens; read and iterated | `mot_joint_wan22`, `mot_idm_wan22` | Matches the EasyWAM classes on small models; not trained |
| [Simple-WAM](https://arxiv.org/abs/2609.34981), [iWAM](https://arxiv.org/abs/2611.33141) ([figure](docs/figures/method_simplewam.svg)) | Video | Shared attention | Pixels; noisy tokens; read after one pass | | 📋 |
| [FoMoVLA](https://arxiv.org/abs/2607.14739), [WM-Query](https://arxiv.org/abs/2610.19825) ([figure](docs/figures/method_query.svg)) | VLM | Any | Query tokens in the backbone; read after one pass | | 📋 |
| [WM-MoT](https://arxiv.org/abs/2610.19825) ([figure](docs/figures/method_mot.svg)) | VLM | Any | Tokens held by an expert of their own | | 📋 |
| [StarVLA](https://arxiv.org/abs/2604.05014)-π | VLM | Cross-attention, every layer | None | | 📋 |

</details>

The world representations, on one LIBERO clip:

![One LIBERO clip shown six ways: current frame, future frame, DINOv2 features, depth, optical flow, point tracks](docs/figures/representations.jpg)

Features (DINOv2), depth (Depth Anything V2) and optical flow (RAFT) are targets in `src/openxam/signals/targets.py`. Point tracks are not a target yet; the panel is made by chaining RAFT flow.

## A model is one spec

| Part | Name in the spec | Meaning |
| --- | --- | --- |
| Tower | `towers` | A set of parameters with its pretrained weights |
| Stream | `streams` | One kind of token, walking through one tower |
| Reads | `reads` | Which streams each stream can attend to |
| Noise plan | `train`, `infer` | What each stream is in training and at inference: clean, noisy or absent |
| Loss | `losses` | Which tokens are supervised, and with what target |

This is `configs/xam/jam_wan22.yaml`: action-only on Wan2.2, plus a head that regresses DINOv2 features of a future frame from the current-frame tokens. The comments carry the marks of the table above.

```yaml
towers:                                                   # A  backbone: a video model, trained
  video:  {kind: wan22, train: full, context: [text], noise_first_frame: true}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:                                                    # B  shared attention at every layer
  obs:    [obs]
  future: [obs, future]
  action: [obs, action, state]
  state:  [obs, action, state]

train:                                                    # 2  the world stream has no tokens
  - {name: act, noisy: [action], absent: [future]}

infer:                                                    # 4  dropped at inference
  act:
    - {denoise: [action], absent: [future], steps: 10}

losses:
  - {stream: action, type: flow, weight: 1.0}
  - stream: obs                                           # 2  a head on the current-frame tokens
    type: feature                                         # 1  2D semantics
    target: future_frames
    frames: [-1]                                          #    the last frame of the clip
    encoder: ./checkpoints/dinov2-small
    weight: 0.5
    training_only: true                                   #    the head is dropped after training
```

Change one thing and it is another model:

| Change | Resulting model | Spec |
| --- | --- | --- |
| Delete the last loss | Action-only, the baseline | `action_only_wan22` |
| `type: feature` to `depth` or `optical_flow` | Depth or optical flow as the target | `signal_depth_wan22`, `signal_flow_wan22` |
| Video tower to VLM tower | The same loss on a vision-language model | `jam_qwen3vl` |
| Make `future` noisy in training, with a loss on it | Fast-WAM | `fastwam_wan22` |
| Also let the action read `future`, and denoise both at inference | Joint WAM | `mot_joint_wan22` |
| Freeze the VLM; the action cross-attends to one layer | GR00T-style VLA | `vla_layer_qwen3vl` |

A spec is checked when it is loaded, before any GPU time: a prediction must not be able to read its own target, a loss needs a stream that is noised in training, and towers that share attention must agree in layers and heads. The [design note](docs/design/multi_tower_core.md) describes the core, and the [signal guide](docs/instructions/config/signals.md) lists the options of a world loss.

## Reproduction

A platform that matches published numbers is one whose comparisons can be trusted, so reproducing representative methods comes before new experiments.

| Model | Trained by | Evaluated by | LIBERO | LIBERO-Plus |
| --- | --- | --- | :---: | :---: |
| Fast-WAM on Wan2.2 (EasyWAM's MoT) | EasyWAM | EasyWAM | 96.7 | 71.7 |
| The same released weights | EasyWAM | OpenXAM | 96.9 | 72.4 |
| `fastwam_wan22` | OpenXAM, seed 0 | OpenXAM | 96.9 | 71.1 |

LIBERO is 4 suites × 10 tasks × 50 episodes. Our LIBERO-Plus numbers are on the 1,506-task subset that ImageWAM and JAM report, one episode per task; EasyWAM's is on all 10,030 tasks. One training seed.

Next targets: JAM on Wan2.2 and on Qwen3.5, and the π and GR00T readouts of StarVLA. What each still needs is in the task list below.

## How to extend it

| To add | Write | No change to |
| --- | --- | --- |
| A method | A spec in `configs/xam/` and a task in `configs/task/` | Python |
| A world representation | One target class in `src/openxam/signals/targets.py`, registered with `register_target` | The core and the towers |
| A backbone | One file under `src/openxam/towers/` that implements the tower interface (`towers/base.py`) | The core and the losses |
| A benchmark | A data config (LeRobot v3.0) and an evaluator under `experiments/<name>/` | The models |

## Where help is wanted

Open an issue before you start on one of these, so that the spec can be agreed first. ✅ done · 🛠 in progress · 📋 open

<details>
<summary><b>Open tasks, with where to start and who owns them</b> (click to open)</summary>

| Task | It unlocks | Start in | State | Owner |
| --- | --- | --- | :---: | --- |
| Multi-tower core: spec, plan, layer loop, checked before any GPU time | Everything | `src/openxam/core/` | ✅ | Shiftmichael |
| A vision-language tower (Qwen3-VL-2B) and the VLA specs | Choice A on a VLM | `src/openxam/towers/vlm.py` | ✅ | kongwanbianjinyu |
| World losses: features, pixels, depth, optical flow, regressed by a head | Choices 1 and 2 | `src/openxam/signals/` | ✅ | kongwanbianjinyu |
| A world loss on any layer, and a token-wise head | JAM's recipe | `signals/signal.py`, options `layer` and `head` | ✅ in code, not in a spec yet | kongwanbianjinyu |
| JAM's recipe: VAE latents as a regression target, robot state as a context token | Reproducing JAM on Wan2.2 | `signals/targets.py`, `towers/wan.py` | 🛠 | kongwanbianjinyu |
| Query tokens as a state of a stream | FoMoVLA, WM-Query; “read after one pass” on a VLM | `core/spec.py`, `towers/vlm.py` | 📋 | |
| An inference plan that holds a stream at pure noise for one pass | Simple-WAM, iWAM | `core/plan.py` | 📋 | |
| A third tower | An expert that holds the world stream; a VLM and a video model in one policy | `core/build.py`, which assembles a backbone and an action tower only | 📋 | |
| Cross-attention to several layers | StarVLA-π | `context` in `core/spec.py` | 📋 | |
| StarVLA's GR00T head: 16-layer DiT with alternating cross- and self-attention, learned tokens, Beta timestep sampling | Reproducing StarVLA-GR00T | `towers/action.py`, `towers/dit.py` | 📋 | |
| More backbones: Qwen3-VL-4B, Qwen3.5, Cosmos-Predict2.5 on the new core | Reproducing JAM on Qwen3.5; more of choice A | `src/openxam/towers/` | 📋 | |
| A trace target: point tracks or the robot's 3D trace | More of choice 1 | `signals/targets.py`, one class | 📋 | |
| A stream of discrete tokens, generated autoregressively | Language plans and code as the world stream | Design note first | 📋 | |
| RoboTwin 2.0 on the new core | A second benchmark | `configs/task/robotwin_xam_*` | 🛠 | kongwanbianjinyu |
| New-core tasks for RoboDojo, RoboCasa365 and VLABench | More benchmarks | `configs/task/` | 🛠 | jackwiencek |

</details>

## Working agreements

- **One change at a time.** A comparison changes one choice and holds the recipe fixed; a result names its spec, commit, seed and simulator version.
- **Seeds.** Two training seeds of the same model differ by several points on LIBERO-Plus. Report at least two before claiming a difference between methods.
- **This repository is public.** Keep unpublished ideas and results in a private repository that installs OpenXAM, and open a pull request once they can be shared. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [experiment plan](docs/experiments.md).

## Documentation

| Section | |
| --- | --- |
| Backbones | [Index](docs/instructions/backbone/README.md) |
| Training data | [Index](docs/instructions/data/README.md) |
| Benchmarks | [Index](docs/instructions/benchmark/README.md) |
| Configuration | [Index](docs/instructions/config/README.md) |
| World losses | [Guide](docs/instructions/config/signals.md) |
| Design of the multi-tower core | [Note](docs/design/multi_tower_core.md) |
| Experiment plan | [Plan](docs/experiments.md) |

The model figures are exported by `docs/figures/export_figures.js` from `docs/figures/model_figure.js`; redraw them when the choices or the methods change.

## Repository layout

```text
OpenXAM/
├── configs/xam/          # Model specs, one YAML file per model
├── configs/task/         # A spec, a dataset and training settings combined
├── src/openxam/core/     # Spec, plan, layer loop, model
├── src/openxam/towers/   # One file per kind of tower: wan, vlm, action, unified
├── src/openxam/signals/  # World targets and prediction heads
├── experiments/          # The evaluator of each benchmark
├── scripts/              # Training and preprocessing entry points
├── docs/                 # Guides, design note and figures, plus EasyWAM's results and blog
└── tests/                # Tests that run on a CPU; tests/gpu/ needs real weights
```

The EasyWAM architectures (Unified, MoT, MoT-Joint, MoT-IDM, Hidden; Wan2.2, Cosmos-Predict2.5, FLUX.2) and its benchmarks (LIBERO, LIBERO-Plus, LIBERO-Pro, RoboTwin, RoboDojo, RoboCasa365, VLABench) are still here under the `*_easywam_*` task names; EasyWAM's own numbers are in [docs/results/result.md](docs/results/result.md).

## License and credits

OpenXAM is released under the [MIT License](LICENSE). It starts from [EasyWAM](https://github.com/OpenMOSS/EasyWAM) by OpenMOSS, imported once at commit `d7c7c5a`; OpenXAM does not follow EasyWAM as an upstream. Code origins and their licenses are listed in [NOTICE.md](NOTICE.md).
