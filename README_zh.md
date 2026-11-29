# OpenXAM

**X-Action Models 的开放平台：每次只改一处，比较 VLA 和 WAM。**

[English](README.md)

视觉语言动作模型（VLA）和世界动作模型（WAM）的主要区别，是什么信息进入了动作生成器：VLM 的知识、视频模型对动态的理解、写下来的计划、光流、触觉。OpenXAM 把这个 X 当成一项设置。一个模型就是一份配置文件，已发表的系统同时改动的那几处，在配置里是分开的字段：骨干、对未来预测什么、这个预测在推理时用不用、多少数据带动作。目标是一套代码，让实验室用不多的 GPU，从公开的预训练权重出发，完成这些模型的微调、推理和评测，并把结果汇成一张别人可以往里加一行的表。

![一个模型和它的五个选择：骨干、动作读出、未来是什么、未来作为损失、推理时用不用未来](docs/figures/architecture.png)

> **状态：早期。** 代码从 [EasyWAM](https://github.com/OpenMOSS/EasyWAM) 的 `d7c7c5a` 提交出发。[现在有什么](#现在有什么)里列的模型都来自 EasyWAM，在本仓库里还没有重跑过。让 X 可以配置的多塔核心在 `src/openxam/core`：配置已经能编译，EasyWAM 的五种结构（MoT、MoT-Joint、MoT-IDM、Unified、Hidden）在小的随机模型上都和旧类完全一致，权重和训练器也接上了。用 `task=libero_xam_<结构>_wan22` 运行，结构是 `fastwam`、`mot_joint`、`mot_idm`、`unified` 或 `hidden`。MoT 用 EasyWAM 发布的 LIBERO 权重在 GPU 上也和旧类一致，能走 LIBERO 评测；另外四种结构还没用真实权重试过。未来信号在 CPU 测试里能跑，也用真实权重在 GPU 上训练过若干步；无动作视频只在 CPU 测试里跑过。视觉语言塔（Qwen3-VL-2B）在 GPU 上和发布的模型一致；它的配置能用真实权重训练，其中一个的短训练权重走完了 LIBERO 评测。未来信号和视觉语言模型都还没有完整的训练结果。基准实验正在开始，谁在跑什么见下面的[进展](#进展)。

## 五个选择

[StarVLA](https://github.com/starVLA/starVLA) 让两个选择可以互换：骨干，以及动作怎么从骨干里读出来。按它 2026 年 11 月的代码，每种框架都只在动作片段上训练，可以另加一项图文数据上的视觉语言损失，没有一种预测未来的量。OpenXAM 保留这两个选择，再加上关于未来的三个。

| | 选择 | 可选项 | 配置里的字段 |
| :---: | --- | --- | --- |
| A | 骨干 | 视频模型（Wan2.2）或视觉语言模型（Qwen3-VL-2B） | `towers` |
| B | 动作读出 | 逐层读，或读某一层的特征 | `reads`，或动作塔的 `context` |
| 1 | 未来是什么 | 视频 latent、冻结编码器的特征、像素。更多的在计划中 | 损失的 `type`，或一路 `future` |
| 2 | 未来作为损失 | 用预测头回归，或由骨干去噪 | `losses` |
| 3 | 推理时的未来 | 不算、和动作一起去噪、先去噪 | `infer` |

还有一项设置属于数据而不是模型：保留动作的示范占多少（`action_label_fraction`）。其余的示范当作无动作视频来训练。

未来信号只通过某一路的 token 接触骨干，动作读出也是这样接触骨干的。所以改 A、B 不用动 1 到 3，反过来也一样。有两条检查在配置上就做，不用等到 GPU 上：

- **预测不能读到自己的目标。** 信号所在的那一路，如果沿读取表能到达装着未来帧的路，就报错。
- **无动作样本要求未来不读动作。** 如果仍在这类样本上训练的损失读得到动作那一路，这个结构就不能用这类样本。

## 未来放在哪里

骨干和动作读出不变，未来可以有五种角色。虚线部分只在训练时存在。

![未来的五种角色：没有、回归、生成后丢掉、和动作一起生成、先生成](docs/figures/future_roles.png)

| 角色 | `configs/xam/` 里的配置 | 状态 |
| --- | --- | --- |
| (a) 没有未来 | 视觉语言骨干上的 `vla_qwen3vl`、`vla_layer_qwen3vl` 和 `action_only_qwen3vl`；视频骨干上的 `action_only_wan22` | 都能用真实权重在 GPU 上训练；还没有完整的训练结果 |
| (b) 回归 | `jam_qwen3vl` 和 `jam_wan22`；`fastwam_future_wan22` 在 (c) 上加了 (b) | 前两个能用真实权重在 GPU 上训练；还没有完整的训练结果 |
| (c) 生成后丢掉 | `fastwam_wan22` | 和 EasyWAM 一致，用发布的权重在 GPU 上也一致 |
| (d) 和动作一起生成 | `mot_joint_wan22` | 在小的随机模型上和 EasyWAM 一致 |
| (e) 先生成未来 | `mot_idm_wan22` | 在小的随机模型上和 EasyWAM 一致 |

未来是什么和它放在哪里，本应互不相干。现在还做不到：

| 未来是什么 | (b) 回归 | (c) 生成后丢掉 | (d)、(e) 推理时用 |
| --- | :---: | :---: | :---: |
| Wan 骨干的视频 latent | 不需要 | ✅ | ✅ |
| 冻结编码器的特征，比如 DINOv2、SigLIP | ✅ | 📋 | 📋 |
| 像素 | ✅ | 📋 | 📋 |
| 深度、光流、点轨迹、潜动作、文字 | 📋 | 📋 | 📋 |

后两列里计划中的格子，需要任何一种未来都能自成一路并被去噪，动作才读得到它。现在只有 Wan 塔的视频 latent 是这样的一路。

## 模型就是配置

| 词 | 配置里的名字 | 含义 |
| --- | --- | --- |
| 塔 | `towers` | 一组参数和它的预训练权重，比如 VLM、视频、动作 |
| 路 | `streams` | 一种 token，比如当前画面、未来视频、动作、机器人状态 |
| 读取表 | `reads` | 每一路能读哪几路，读的时候训练信号回不回传 |
| 噪声安排 | `train`、`infer` | 每一路在训练和各个推理程序里是干净、带噪，还是不存在 |
| 损失 | `losses` | 监督什么：动作、未来视频、未来特征等 |

下面是 `configs/xam/fastwam_future_wan22.yaml`：加了一个未来信号的 FastWAM。注释标出了五个选择。

```yaml
towers:                                           # A  骨干
  video:  {kind: wan22, train: full, context: [text], noise_first_frame: true}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}    # 1  未来是视频 latent
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:                                            # B  动作读出：谁读谁，逐层读
  obs:    [obs]
  future: [obs, future]
  action: [obs, action, state]                    #    这里的动作不读未来
  state:  [obs, action, state]

train:
  - {name: joint, noisy: [future, action]}

infer:                                            # 3  推理时的未来
  act:                                            #    不算
    - {denoise: [action], absent: [future], steps: 10}
  act_and_imagine:                                #    也生成出来，供查看
    - {denoise: [future, action], steps: 10}

losses:                                           # 2  未来作为损失
  - {stream: action, type: flow, weight: 1.0}
  - {stream: future, type: flow, weight: 1.0}     #    由骨干去噪
  - stream: obs                                   #    预测头从当前画面回归
    type: feature                                 # 1  未来是冻结编码器的特征
    name: future_dino
    target: future_frames
    frames: [-1]                                  #    这段视频的最后一帧
    encoder: ./checkpoints/dinov2-small
    grid: 4
    metric: cosine
    weight: 0.5
    training_only: true
```

让动作读未来（`action: [obs, future, action, state]`，`state` 同样），只保留 `act_and_imagine`，它就成了角色 (d)，也就是 `mot_joint_wan22`。已知的模型都是这样的条目：

| 模型 | 塔 | 读取表 | 推理时 | 额外损失 |
| --- | --- | --- | --- | --- |
| π0 这类 VLA | VLM、动作 | 动作读 VLM | 只去噪动作 | 无 |
| JAM | 骨干、动作 | 动作读骨干 | 只去噪动作 | 未来特征，训完丢掉预测头 |
| FastWAM | 视频、动作 | 动作只读当前画面 | 只去噪动作 | 未来视频 |
| OpenWAM-α | 视频、动作 | 动作和未来视频互读 | 两路同步去噪 | 未来视频 |
| AW-0 | 代码、视频、动作 | 视频读代码，动作读代码和视频 | 三路一起去噪 | 未来视频、代码 |
| 给定动作预测未来 | 视频、动作 | 未来视频读动作 | 动作干净，只去噪视频 | 未来视频 |

[设计草案](docs/design/multi_tower_core_zh.md)里有每一种的完整配置，[未来信号的说明](docs/instructions/config/signals_zh.md)列出了一个信号的所有选项。

## 现在有什么

这一组都来自 EasyWAM，在本仓库里还没有重跑过。EasyWAM 自己报告的数字见 [docs/results/result_zh.md](docs/results/result_zh.md)。

- **结构：** Unified、MoT、MoT-Joint、MoT-IDM、Hidden，都支持全量微调和 LoRA。
- **骨干：** Wan2.2-TI2V-5B、Cosmos-Predict2.5-2B、FLUX.2 Klein-4B。
- **基准：** LIBERO、LIBERO-Plus、LIBERO-Pro、RoboTwin、RoboDojo、RoboCasa365、VLABench。

在多塔核心上新加的，都在 Wan2.2 上：

- **五种结构写成配置**：`configs/xam/*_wan22.yaml`。
- **未来信号：** 之后某一帧的冻结视觉编码器特征或像素，由一组可学习的查询从任何读不到它的路预测。
- **无动作视频：** 没有动作的示范训练视频损失和各个信号。
- **视觉语言骨干：** Qwen3-VL-2B 做成一个塔，动作塔通过共享注意力或读某一层来读它，`configs/xam/*_qwen3vl.yaml`。

## 进展

开发和实验的进展表只维护一份，在英文 README 的 [Status](README.md#status) 一节：哪些在开发、哪些在跑、各由谁负责。实验怎么命名、权重放在哪、结果怎么报告，见[实验计划](docs/experiments_zh.md)。

## 快速开始

```bash
conda create -n openxam python=3.10 -y
conda activate openxam
pip install -U pip
pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

准备好[骨干](docs/instructions/backbone/README_zh.md)和[训练数据](docs/instructions/data/README_zh.md)后：

```bash
python scripts/precompute_text_embeds.py task=libero_easywam_mot_wan22
NPROC_PER_NODE=8 bash scripts/train_zero1.sh task=libero_easywam_mot_wan22
python experiments/libero/run_libero_manager.py task=libero_easywam_mot_wan22 ckpt=<path/to/checkpoint.pt>
```

task 和类名暂时保留 `easywam` 前缀，等新的核心替换它们时再改。同一个模型在新核心上，再加一个未来信号，再只保留 20% 示范的动作：

```bash
python scripts/train.py task=libero_xam_fastwam_wan22
python scripts/train.py task=libero_xam_fastwam_future_wan22
python scripts/train.py task=libero_xam_fastwam_future_wan22 data.train.action_label_fraction=0.2
```

后两条目前只在 CPU 测试里跑过。

不需要 GPU 和仿真器的测试：

```bash
python tests/test_package_imports.py
python tests/test_core_spec.py
python tests/test_core_plan.py
python tests/test_parity_mot.py         # 需要 PyTorch
python tests/test_parity_structures.py  # 需要 PyTorch
python tests/test_trainer_smoke.py      # 需要 PyTorch 和 Accelerate
python tests/test_hydra_configs.py      # 需要 Hydra
python tests/test_signals.py            # 需要 PyTorch
```

## 文档

| 内容 | 中文 | English |
| --- | --- | --- |
| 骨干 | [索引](docs/instructions/backbone/README_zh.md) | [Index](docs/instructions/backbone/README.md) |
| 训练数据 | [索引](docs/instructions/data/README_zh.md) | [Index](docs/instructions/data/README.md) |
| 基准 | [索引](docs/instructions/benchmark/README_zh.md) | [Index](docs/instructions/benchmark/README.md) |
| 配置 | [索引](docs/instructions/config/README_zh.md) | [Index](docs/instructions/config/README.md) |
| 未来信号和无动作视频 | [说明](docs/instructions/config/signals_zh.md) | [Guide](docs/instructions/config/signals.md) |
| 多塔核心的设计 | [草案](docs/design/multi_tower_core_zh.md) | [Note](docs/design/multi_tower_core.md) |
| 实验计划 | [计划](docs/experiments_zh.md) | [Plan](docs/experiments.md) |

上面两张图由 `docs/figures/make_figures.py` 画出。图里写了现在能跑什么，情况变了要重画。

## 目录结构

```text
OpenXAM/
├── configs/        # 数据、模型、task 和训练配置
├── docs/           # 使用指南、设计草案和图，以及 EasyWAM 的结果和博客
├── experiments/    # 基准评测
├── scripts/        # 训练和预处理入口
├── src/openxam/    # 核心、塔、信号、模型、数据流程、运行时和训练器
└── tests/          # 能在 CPU 上跑的测试
```

## 参与开发

见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证和致谢

OpenXAM 使用 [MIT 许可证](LICENSE)。它从 OpenMOSS 的 [EasyWAM](https://github.com/OpenMOSS/EasyWAM) 出发，在 `d7c7c5a` 提交一次性导入，之后不再跟随它的更新。代码来源和对应许可证见 [NOTICE.md](NOTICE.md)。模型权重不在本仓库里，各有自己的许可证。
