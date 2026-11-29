# 未来信号和无动作视频

[English](signals.md) | [配置索引](README_zh.md) | [返回 README](../../../README_zh.md)

未来信号是训练时让模型从某一路 token 预测的一个未来量：之后某一帧的特征、像素、深度，或者流向它的光流。它是模型配置（`configs/xam/*.yaml`）里 `losses` 下的一项。它和塔、动作标签、推理程序一起，是做对比时可以单独改动、其余保持不变的四个轴：

| 轴 | 在哪里设置 |
| --- | --- |
| 骨干 | 配置里的 `towers` |
| 未来信号 | `losses` 下的 `feature`、`pixel`、`depth` 或 `optical_flow` 项 |
| 带动作的示范占多少 | 数据集的 `action_label_fraction` 或 `action_label_file` |
| 推理预算 | `infer` 程序和它的 `steps` |

## 加一个信号

`configs/xam/fastwam_future_wan22.yaml` 是加了一个信号的 FastWAM：当前画面的 token 预测这段视频最后一帧的 DINOv2 特征。

```yaml
losses:
  - {stream: action, type: flow, weight: 1.0}
  - {stream: future, type: flow, weight: 1.0}
  - stream: obs                # 预测从哪一路 token 读出
    type: feature              # 冻结编码器的 patch 特征
    name: future_dino
    target: future_frames
    frames: [-1]               # 这段视频的最后一帧
    encoder: ./checkpoints/dinov2-small
    grid: 4
    metric: cosine
    weight: 0.5
    training_only: true
```

```bash
python scripts/train.py task=libero_xam_fastwam_future_wan22
```

损失在日志里叫 `loss_future_dino` 和 `weighted_loss_future_dino`。推理不变：预测头只在训练时用。

同一个骨干上还有三份配置，两两只差一处，可以直接对比：

| 配置 | task | 训练时未来做什么 |
| --- | --- | --- |
| `action_only_wan22` | `libero_xam_action_only_wan22` | 什么都不做。未来不出现（`absent: [future]`），只有动作损失 |
| `jam_wan22` | `libero_xam_jam_wan22` | 在 `action_only_wan22` 上加上面这个信号。视频塔从不生成未来 |
| `fastwam_wan22` | `libero_xam_fastwam_wan22` | 视频塔生成未来，不加信号 |

前两个 task 设了 `eval_every: 0`，因为训练中的评估要生成未来视频。

| 选项 | 意思 | 默认 |
| --- | --- | --- |
| `stream` | 预测从哪一路的 token 读出 | 必填 |
| `type` | `feature`：冻结视觉编码器的 patch 特征。`pixel`：低分辨率的画面本身，不需要额外模型。`depth`：冻结的单目深度模型给出的深度。`optical_flow`：冻结的 RAFT 模型给出的光流 | 必填 |
| `target` | `future_frames`：之后几帧的这个量。`first_frame`：当前帧的同一个量，用来对照起作用的是不是未来 | 必填 |
| `frames` | 用 `future_frames` 时，预测这段视频的哪几帧。1 是当前帧之后的第一帧，-1 是最后一帧 | `[-1]` |
| `name` | 日志和权重里的名字 | `<type>_<stream>` |
| `weight` | 在总损失里的系数 | 1.0 |
| `metric` | `mse`、`cosine` 或 `smooth_l1` | `mse` |
| `normalize_target` | 每个目标 token 在通道上做标准化 | `false` |
| `predictor` | 查询式预测头的 `{dim, depth, heads, dropout}` | `{512, 2, 8, 0.0}` |
| `grid` | 每帧的目标 token 数是 `grid × grid` | 4（`feature`），8（其他） |
| `encoder` | `feature`：编码器的路径或 Hugging Face 名字，比如 DINOv2、SigLIP | 必填 |
| `estimator` | `depth`：深度模型的路径或 Hugging Face 名字，比如 Depth Anything V2。`optical_flow`：torchvision RAFT 权重文件的路径 | 必填 |
| `image_size` | 送进冻结模型前，画面或每个视角缩放到的边长 | 编码器自己的（`feature`），518（`depth`），224（`optical_flow`） |
| `patch` | `pixel`、`depth`、`optical_flow`：低分辨率图上一个块的边长 | 4 |
| `views` | `depth`、`optical_flow`：一帧里左右拼接的相机数。每个视角单独处理 | 1 |
| `reference` | `optical_flow`：`previous` 从所选帧的前一帧算光流，也就是那个时刻的运动。`current` 从当前帧算 | `previous` |
| `model`、`iterations`、`unit` | `optical_flow`：`raft_large` 或 `raft_small`、迭代次数、光流长度为 1 对应画面边长的多少 | `raft_large`、12、0.05 |

深度没有绝对尺度，所以每张深度图先减去中位数、除以标准差，再作为目标。各种信号的损失大小不同：在 LIBERO 上训练几十步后，深度损失在 1 附近，光流损失在 0.5 附近，DINOv2 特征上的余弦损失在 0.4 附近。所以同一个 `weight` 对它们是相近的推动，不是完全相同的。

冻结的编码器不参与训练，也不写进权重。它在第一个训练批到来时才加载。

## 读哪一路

预测不能读到自己的目标。配置检查会沿着读取表走遍每一种训练方式：如果信号读的那一路能到达装着未来帧的路（不管带不带噪），就报错。现有结构里：

| 结构 | 信号可以读的路 |
| --- | --- |
| FastWAM | `obs`、`action`、`state` |
| MoT-Joint | `obs` |
| MoT-IDM | `obs`、`obs_c` |
| Hidden | `obs` |
| Unified | 没有：当前画面读状态 token，状态 token 读未来 |

信号只通过这一路的 token 接触塔。所以等 VLM 塔做好以后，同一项配置可以原样接到它的 prompt 路上，目标相同，预测头相同。

如果要做的是表征对齐，也就是把装着带噪目标的 token 对齐到它的干净特征，写 `may_see_target: true`。

## 用无动作视频训练

在数据集配置里把一部分示范标成无动作：

```bash
python scripts/train.py task=libero_xam_fastwam_future_wan22 data.train.action_label_fraction=0.2
```

| 选项 | 意思 |
| --- | --- |
| `action_label_fraction`、`action_label_seed` | 每个数据集保留这个比例的 episode 的动作，用种子抽一次 |
| `action_label_file` | 直接列出有标签的 episode：`{"<数据集>": [episode 编号]}`，用于按任务均衡的划分。数据集用它的目录或目录的最后一段来指名 |

没有标签的 episode 的样本带 `has_action: False`。模型把它的动作换成零，不计入动作损失；动作损失在这一批有标签的样本上取平均。其余损失，也就是视频损失和各个信号，在所有样本上训练。

这样做有一个前提：仍然在这类样本上训练的损失，都不能看到动作那一路。FastWAM、MoT-Joint、MoT-IDM、Hidden 满足。Unified 和 `predict_mix` 不满足，因为它们的未来视频读动作；用带无标签样本的批训练它们会报错，并指出是哪一条读取。

## 推理预算

配置里的 `infer` 一节写明模型能跑哪些程序、各多少步，比如 `act`（只去噪动作）和 `act_and_imagine`（同时去噪未来视频）。评测时的步数由 `eval_num_inference_steps` 设置。写了 `training_only: true` 的信号对它们都没有影响。

## 加一种目标

目标把画面变成 token。写一个类，登记到一种损失类型下：

```python
# src/openxam/signals/targets.py
class DepthTarget:
    def __init__(self, model: str, grid: int = 8):
        self.tokens_per_frame = grid * grid
        self.token_dim = 1
        ...

    @torch.no_grad()
    def __call__(self, frames):          # [N, 3, H, W]，取值在 [-1, 1]
        ...
        return tokens                    # [N, tokens_per_frame, token_dim]

# src/openxam/signals/signal.py
TARGETS = {FEATURE: VisionFeatureTarget, PIXEL: PixelPatchTarget, DEPTH: DepthTarget}
```

再把这个类型加进 `src/openxam/core/spec.py` 的 `LOSS_TYPES` 和 `SIGNAL_LOSSES`，这样配置仍然可以不依赖 PyTorch 来检查。构造函数的参数就是这项损失的选项；写错的选项会报错，并列出可用的。预训练模型要冻结，并像 `VisionFeatureTarget` 那样放在普通列表里。

## 核对到什么程度

`python tests/test_signals.py` 在 CPU 上用很小的随机塔运行：上面这些检查、损失和它的梯度、补齐的帧、权重存取、训练器、推理不变、无动作样本。还没有跑过：GPU 上的真实骨干，以及真实数据上的数据集选项。
