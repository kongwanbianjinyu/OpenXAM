# OpenXAM 多塔核心：接口草案

状态：配置检查和编译已实现。EasyWAM 的五种结构（MoT、MoT-Joint、MoT-IDM、Unified、Hidden）都已跑在这套核心上，骨干是 Wan2.2，能走训练器。MoT 已经用 EasyWAM 发布的权重在 GPU 上核对过，另外四种结构还差真实权重和 GPU 上的验证。

## 1. 要解决什么

现在每种结构是一个类。EasyWAM 的五种结构加联合注意力，大约 5,200 行，里面的注意力规则、加噪方式、推理循环都写死在各自的方法里。想加一种信息，或者换一下谁读谁，就要再写一个类。

这个核心要做到三件事：

- **换结构只改配置**：VLA 和 WAM 用同一套代码。
- **加信息来源只加一座塔或一路 token**：不碰训练器和评测。
- **配置错了，在用 GPU 之前就报错**。

训练器和各基准的评测不动。新模型对外提供和现在一样的方法，所以它们不用改。

## 2. 五个词

| 词 | 配置里的名字 | 意思 |
| --- | --- | --- |
| 路 | `streams` | 一类 token，比如当前画面、未来视频、动作、机器人状态 |
| 塔 | `towers` | 一组参数和它的预训练权重。一座塔可以走几路 token |
| 读取表 | `reads` | 每一路能读哪几路，读的时候训练信号回不回传 |
| 噪声安排 | `train`、`infer` | 每一路在训练和推理时是干净、带噪，还是不存在 |
| 损失 | `losses` | 监督哪一路，用什么目标 |

模型的信息来源分三个时刻进入，正好对应这几项：预训练权重在**塔**里，训练信号在**损失**里，推理时的输入在**读取表和噪声安排**里。

## 3. 一个完整的例子：FastWAM

```yaml
# example: fastwam
towers:
  video:  {kind: wan22, train: full, context: [text]}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  obs:    [obs]
  future: [obs, future]
  action: [obs, action, state]
  state:  [obs, action, state]

train:
  - {name: joint, noisy: [future, action]}

infer:
  act:
    - {denoise: [action], absent: [future], steps: 10}
  act_and_imagine:
    - {denoise: [future, action], steps: 10}

losses:
  - {stream: action, type: flow, weight: 1.0}
  - {stream: future, type: flow, weight: 1.0}
```

逐段说明：

- **`towers`**：`train` 取 `full`、`lora` 或 `frozen`。`context` 是这座塔每层交叉注意力读的固定序列。`init` 决定动作塔怎么初始化：`from_video` 是现在的做法，从视频塔权重推出来；`random` 是随机初始化。仓库里复现 EasyWAM MoT 系列的配置还写了 `noise_first_frame: true`：当前画面也抽一份噪声再丢掉，和旧类一样。它只改变随机数落在哪里，新配置不用写。
- **`streams`**：`tower` 说明这一路走哪座塔。没有 `tower` 的路（这里的 `text`）只是一段固定序列。
- **`reads`**：一行一个读者。这里动作读当前画面，不读未来视频，这正是 FastWAM 的定义。未来视频不读动作。
- **`train`**：一种训练方式一项。`noisy` 里的路加噪，其余都是干净的。每路的噪声水平各自抽取，要共用就写 `tie`。
- **`infer`**：命名的推理程序，每个由一个或几个阶段组成。`act` 里未来视频不存在，只去噪动作；`act_and_imagine` 同时生成未来视频，用来看模型想象了什么。
- **`losses`**：`flow` 是现在的流匹配损失。

每路的噪声分布继续用现有的调度器（`video_scheduler`、`action_scheduler`），这里没写出来。

读取还可以写成完整形式：

```text
{from: future, grad: false, pattern: frame_causal}
```

- `grad: false`：读的时候不回传训练信号，也就是把这一路的 K、V 从计算图上断开。
- `pattern`：`full` 是全读，`frame_causal` 是每帧只读自己和之前的帧，`causal` 是语言模型的逐 token 因果。

## 4. 其他结构怎么写

下面只写和上一个例子不同的部分。

### VLA，π0 这一类

```yaml
# example: vla
towers:
  vlm:    {kind: qwen3_vl, train: frozen}
  action: {kind: action_dit, hidden_dim: 1024, init: random, train: full}

streams:
  prompt: {tower: vlm,    data: [first_frame, instruction]}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  prompt: [{from: prompt, pattern: causal}]
  action: [prompt, action, state]
  state:  [prompt, action, state]

train:
  - {name: act, noisy: [action]}

infer:
  act:
    - {denoise: [action], steps: 10}

losses:
  - {stream: action, type: flow}
```

VLM 训练时动作的信号不回传（"知识隔离"），只需把 VLM 改成可训练，再把读取改成：

```text
action: [{from: prompt, grad: false}, action, state]
```

### JAM：训练时预测未来特征，推理时丢掉

和 VLA 的区别只在骨干可训练，以及多一项损失：

```yaml
# example: jam
towers:
  vlm:    {kind: qwen3_vl, train: full}
  action: {kind: action_dit, hidden_dim: 1024, init: random, train: full}

streams:
  prompt: {tower: vlm,    data: [first_frame, instruction]}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  prompt: [{from: prompt, pattern: causal}]
  action: [prompt, action, state]
  state:  [prompt, action, state]

train:
  - {name: act, noisy: [action]}

infer:
  act:
    - {denoise: [action], steps: 10}

losses:
  - {stream: action, type: flow}
  - {stream: prompt, type: feature, encoder: dinov2, target: future_frames, training_only: true}
```

### 视频和动作一起去噪

EasyWAM-MoT-Joint：动作读未来视频，未来视频不读动作。

```yaml
# example: mot_joint
towers:
  video:  {kind: wan22, train: full, context: [text]}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  obs:    [obs]
  future: [obs, future]
  action: [obs, future, action, state]
  state:  [obs, future, action, state]

train:
  - {name: joint, noisy: [future, action]}

infer:
  act_and_imagine:
    - {denoise: [future, action], steps: 10}

losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

OpenWAM-α 的互读，只是未来视频那一行多读动作：

```text
future: [obs, future, action, state]
```

### 给定动作预测未来

在上面的模型上加一种训练方式和一个推理程序。`reads` 写在某一项里时，只替换这一项用到的行。

```yaml
# example: predict_mix
towers:
  video:  {kind: wan22, train: full, context: [text]}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  obs:    [obs]
  future: [obs, future]
  action: [obs, future, action, state]
  state:  [obs, future, action, state]

train:
  - {name: joint, weight: 0.5, noisy: [future, action]}
  - name: predict
    weight: 0.5
    noisy: [future]
    reads:
      future: [obs, future, action, state]
      action: [obs, action, state]
      state:  [obs, action, state]

infer:
  act_and_imagine:
    - {denoise: [future, action], steps: 10}
  predict:
    - denoise: [future]
      steps: 10
      reads:
        future: [obs, future, action, state]
        action: [obs, action, state]
        state:  [obs, action, state]

losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

### 先生成视频，再出动作

EasyWAM-MoT-IDM 同时放两份视频：一份用来学生成，一份给动作读。第二份一半时间干净、一半时间带噪。推理分两个阶段，第一阶段的结果通过 `use` 交给第二阶段。

```yaml
# example: mot_idm
towers:
  video:  {kind: wan22, train: full, context: [text]}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:     {encoder: umt5}
  obs:      {tower: video,  data: first_frame}
  future:   {tower: video,  data: future_frames}
  obs_c:    {tower: video,  data: first_frame}
  future_c: {tower: video,  data: future_frames}
  action:   {tower: action, data: action}
  state:    {tower: action, data: proprio}

reads:
  obs:      [obs]
  future:   [obs, future]
  obs_c:    [obs_c]
  future_c: [obs_c, future_c]
  action:   [obs_c, future_c, action, state]
  state:    [obs_c, future_c, action, state]

train:
  - {name: teacher_forcing, noisy: [future, action], sometimes_noisy: {future_c: 0.5}}

infer:
  act_and_imagine:
    - {denoise: [future], absent: [obs_c, future_c, action, state], steps: 10}
    - {denoise: [action], absent: [obs, future], use: {future_c: future}, steps: 10}

losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

### 读视频塔的中间特征

EasyWAM-Hidden：动作塔通过交叉注意力读视频塔第 17 层的特征，不回传训练信号。推理时未来视频不去噪，停在纯噪声上跑一次，用 `hold` 表示。视频塔只需要跑到第 17 层。`act_and_imagine` 同时生成视频，动作读的仍是第一步的特征：一个阶段里，读别的塔的特征只在第一步读一次。

```yaml
# example: hidden
towers:
  video:  {kind: wan22, train: full, context: [text]}
  action:
    kind: action_dit
    hidden_dim: 1024
    init: from_video
    train: full
    context: [{from: video, layer: 17, grad: false}]

streams:
  text:   {encoder: umt5}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  obs:    [obs]
  future: [obs, future]
  action: [action, state]
  state:  [action, state]

train:
  - {name: joint, noisy: [future, action]}

infer:
  act:
    - {denoise: [action], hold: [future], steps: 10}
  act_and_imagine:
    - {denoise: [future, action], steps: 10}

losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

### 单塔

EasyWAM-Unified：动作和状态也走视频塔，两路共用一个噪声水平。

```yaml
# example: unified
towers:
  video: {kind: wan22, train: full, context: [text]}

streams:
  text:   {encoder: umt5}
  obs:    {tower: video, data: first_frame}
  future: {tower: video, data: future_frames}
  action: {tower: video, data: action}
  state:  {tower: video, data: proprio}

reads:
  obs:    [obs, state]
  future: [obs, future, action, state]
  action: [obs, future, action, state]
  state:  [obs, future, action, state]

train:
  - {name: joint, noisy: [future, action], tie: [[future, action]]}

infer:
  act_and_imagine:
    - {denoise: [future, action], tie: [[future, action]], steps: 10}

losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

### 三路：代码、视频、动作

AW-0 的信息顺序是代码→视频→动作。

```yaml
# example: aw0
towers:
  code:   {kind: masked_lm, train: full}
  video:  {kind: cosmos25, train: full, context: [text]}
  action: {kind: action_dit, hidden_dim: 1024, init: from_video, train: full, context: [text]}

streams:
  text:   {encoder: cosmos_reason}
  code:   {tower: code,   data: [first_frame, instruction, program]}
  obs:    {tower: video,  data: first_frame}
  future: {tower: video,  data: future_frames}
  action: {tower: action, data: action}
  state:  {tower: action, data: proprio}

reads:
  code:   [code]
  obs:    [code, obs]
  future: [code, obs, future]
  action: [code, obs, future, action, state]
  state:  [code, obs, future, action, state]

train:
  - {name: joint, noisy: [code, future, action]}

infer:
  act_and_imagine:
    - {denoise: [code, future, action], steps: 4}

losses:
  - {stream: code, type: masked}
  - {stream: action, type: flow}
  - {stream: future, type: flow}
```

## 5. Python 接口

```text
src/openxam/core/spec.py     配置的数据结构和检查，不依赖 PyTorch
src/openxam/core/plan.py     把配置编译成执行计划，不依赖 PyTorch
src/openxam/core/driver.py   逐层运行
src/openxam/core/model.py    XAMModel：训练器和评测调用的入口
src/openxam/towers/          每种塔一个文件：base、dit、wan、action、unified
```

### 塔

一座塔要提供这些方法。现在 `MoT._build_expert_attention_io` 和 `_apply_post_block` 里按塔类型分支的代码，都搬进了 `towers/dit.py`。

```python
class Tower(nn.Module):
    num_layers: int
    num_heads: int
    head_dim: int

    # 训练
    def prepare(self, sample) -> dict: ...                 # 原始批次变成干净输入
    def add_noise(self, batch, plan, timesteps) -> None: ...
    def add_optional_noise(self, batch, plan) -> None: ... # 只是有时加噪的路，在其余噪声之后
    def embed(self, batch, context) -> TowerState: ...     # 输入变成 token

    # 每一层
    def qkv(self, layer, x, state): ...                    # 注意力之前：q、k、v
    def finish(self, layer, attn_out, carry, state): ...   # 注意力之后：输出投影、交叉注意力、前馈
    def run_block(self, layer, x, mask, state): ...        # 只读自己时，整层一次跑完

    # 收尾
    def readout(self, stream, x, state) -> Tensor: ...
    def flow_loss(self, stream, prediction, batch) -> Tensor: ...

    # 别的塔读这座塔的特征
    def project_features(self, features) -> Tensor: ...    # 读的一方：把特征变成交叉注意力的输入
    def feature_mask(self, batch, state): ...              # 被读的一方：哪些 token 可读

    # 推理
    def start(self, stream, request) -> Tensor: ...        # 去噪的起点
    def embed_step(self, plan, request, latents, timesteps) -> TowerState: ...

    # 存权重
    def checkpoint_parts(self) -> dict: ...                # 这座塔要存的模块和名字
```

视频塔可以同时跑几段视频，每段是一路当前画面加一路未来视频，比如 IDM 的两份视频。

只读自己的塔（比如 VLM）可以更简单。它不用和别的塔逐层交替，一次跑完，交出每层的 K、V 就行。对冻结的 VLM，这就是 Hugging Face 模型返回的 `past_key_values`，不用改它的内部。

### 执行计划

```python
spec = ModelSpec.load("configs/xam/fastwam_wan22.yaml")   # 这一步做所有检查
plans = plan_infer(spec, "act")                           # 每个阶段一份计划
```

计划里有：

- **token 的排列**：每一路在序列里的位置。
- **注意力结构**：`plan.segments(...)` 直接对应现在的 `AttentionSegment`。有 `grad: false` 的读取时，段里记下哪些范围要断开，运行时逐段做注意力。
- **可以缓存的塔**：干净的路，如果它读的路也都不变，这一阶段只算一次。一座塔的路全部不变时，整座塔只跑一次。现在手写的 `prefill_video_cache` 由这条规则推出来。
- **塔的分组和顺序**：互相读的塔放进一组，组内逐层交替。读别的塔特征的塔单独一组，排在被读的塔后面。Hidden 就是先跑视频塔、再跑动作塔。

### 逐层运行

`core/driver.py` 里的 `run_layers` 每层做三件事：各塔算 q、k、v，合起来做一次注意力，各塔收尾。

一座塔只读自己时，比如 Unified 的唯一一座塔、Hidden 的两座塔、IDM 先生成视频的阶段，就整层一次跑完，不拆成两半。两种跑法的区别在旋转位置编码：拆开时按 float32 算，整层跑时按模型精度算，bfloat16 下结果不同。这样选和 EasyWAM 各个类的做法一致。

### 模型入口

`XAMModel` 提供和 EasyWAM 类相同的入口：`training_loss`、`infer_action_batch`、`infer_joint_batch`、`infer_action`、`infer_joint`、`infer`、`encode_prompt`、`save_checkpoint`、`load_checkpoint`，属性名（`dit`、`video_dit`、`state_encoder`、`vae` 等）也相同。所以训练器和评测不用改。

权重格式也不变：新旧两边存的权重可以互相读。

配置里写 `_target_: openxam.runtime.create_xam` 和 `spec: fastwam_wan22`，就会用新核心。五种结构都有现成的 LIBERO 任务：`task=libero_xam_<结构>_wan22`，结构是 `fastwam`、`mot_joint`、`mot_idm`、`unified`、`hidden`。

塔之间互相读时，权重存在 `mot` 下面，和 EasyWAM 的 MoT 系列一样。不互相读时存在 `dit` 下面，和 Unified、Hidden 一样。只能边想象边出动作的模型，比如 MoT-Joint，没有单独的 `act` 程序，出动作时跑 `act_and_imagine`。

测试时切断某一路读取，只要在阶段里写 `cut: ["action<-future"]`。给定动作预测未来的入口 `predict_future` 还没加。

## 6. 配置检查

下面这些错误在加载配置时就报，不用等到 GPU 上：

| 检查 | 例子 |
| --- | --- |
| 名字都存在 | 读取表里写错了路名 |
| 每一路都有读取行 | 某一路没写谁能读 |
| 联合读取的两座塔层数和头数相同 | Wan 30 层的视频塔和 28 层的 VLM 互读 |
| 损失对得上噪声 | `flow` 损失的路在所有训练方式里都没加噪，这项损失永远是 0 |
| 预测读不到自己的目标 | 未来特征的损失挂在未来视频那一路上，或挂在读得到未来视频的动作路上 |
| 去噪的路训练过 | 推理要去噪一路，但没有任何训练方式给它加过噪 |
| 推理不读训练没见过的状态 | 训练时动作读带噪的未来视频，推理时未来视频不存在 |
| 读取表在推理时和某种训练方式一致 | 推理时未来视频读动作，但训练时从没这样读过 |
| 读特征的塔排得出先后 | 动作塔读视频塔的特征，视频塔又读动作塔的特征 |
| 读特征的塔不和被读的塔互相读 | 动作塔既读视频塔第 17 层，又在联合注意力里读视频 |
| 被读特征的塔在场 | 推理阶段把视频塔的路都设成不存在，动作塔却要读它的特征 |

最后两条能防住一类很难查的错误：代码能跑，分数却莫名其妙地低。

## 7. 从现有代码迁移

| 现在 | 之后 |
| --- | --- |
| `EasyWAMMoT` 等五个类 | 配置文件 + `XAMModel` |
| `MoT.forward` | `core/driver.py` |
| `_build_expert_attention_io`、`_apply_post_block` | 各塔的 `qkv`、`finish` |
| 各类的 `_build_*_mask` | 读取表编译 |
| `prefill_video_cache` | 计划里的可缓存路 |
| `video_attention_mask_mode` | 写进读取表 |
| `runtime.create_easywam_*` | `create_model(spec)` |
| 训练器、评测 | 不变 |

顺序：MoT → MoT-Joint → Unified → IDM → Hidden → VLM 塔。六步都已完成，VLM 塔见第 11 节。

每迁移一种结构，用很小的随机塔做一次一致性测试：新旧两条路径用相同的权重和输入，`training_loss` 和动作输出要一致。这一步需要 PyTorch，但不需要 GPU。五种结构都已通过，但旧类暂时保留：GPU 上用真实权重比对时还要用它们，FLUX 也还在用。

## 8. 已定的决定

1. **读取表按路写，所有层相同。** NUS OpenWAM 有只在部分层连接的选项，第一版不支持。
2. **联合读取的塔层数和头数必须相同。** 不同深度的走交叉注意力读特征。
3. **第一个 VLM 用 Qwen3-VL-2B。** 真正的 π0.5 权重要单独实现一种塔，放到后面。
4. **动作塔的初始化是配置项 `init`。** 复现已有模型时沿用现在的做法，做公平比较时都从随机开始。
5. **FLUX 暂不迁移。** 它的块结构和训练目标都和另外两种骨干不同，第一版只做 Wan 和 Cosmos，FLUX 暂时留在旧类里。
6. **每个小批只用一种训练方式。** 按权重抽取，这样注意力结构在一个小批内固定。

## 9. 核对到什么程度

**已核对：**

- **结构**：读取表编译出的注意力结构，和 EasyWAM 的 MoT、MoT-Joint、IDM、Unified 逐段一致，也和 NUS OpenWAM 的四种可见方式逐位一致（`tests/test_core_plan.py`）。这里的现有逻辑是照源码重新写的，这样测试不需要 PyTorch。
- **配置检查**：第 6 节的检查都有测试，每一项都用写错的配置确认能报错（`tests/test_core_spec.py`）。
- **五种结构的数值**：用很小的随机塔，把同一批模块接到旧类和 `XAMModel` 上，loss、全部梯度、采样出的动作和生成的视频都逐位相同（`tests/test_parity_mot.py`、`tests/test_parity_structures.py`）。打开梯度检查点或交叉注意力缓存、换成另外两种视频可见方式、用 bfloat16、编译推理步骤时也相同。
- **这些比较有效**：把读取表或 Hidden 读的层改掉，结果会变。故意让所有塔都拆开跑，IDM、Unified、Hidden 会对不上；故意让 MoT 系列不给当前画面抽噪声，它们的训练会对不上。
- **权重**：新旧两边存的权重互相读取后，动作逐位相同；读到别的结构的权重会报错。参数名和旧类逐个相同。
- **训练器**：真实的 `EasyWAMTrainer` 在 CPU 上能训练五种结构、存权重、再读回来（`tests/test_trainer_smoke.py`）。MoT 还测了中断后接着训：权重、步数和优化器都恢复了，之后的步骤和不中断的训练不逐位相同，旧类也一样。
- **评测后接着训练**：评测在 inference mode 下跑。原来的缓存会把这时算的位置编码交给之后的训练步，训练步就会报错，旧类也一样。先只用当前画面出动作、再生成视频、再训练，就能复现。现在两种模式各缓存各的，五种结构都测过。
- **Hydra 配置**：五个 `task=libero_xam_*_wan22` 都能组合出来，除模型入口外和旧任务相同。挪进配置文件的设置（Hidden 读第几层、IDM 的加噪概率）和旧配置一致（`tests/test_hydra_configs.py`）。
- **`grad: false`**：断开后输出不变，视频塔收不到动作损失的梯度。
- **MoT 的真实权重**：用 EasyWAM 发布的 `EasyWAM-MoT-Wan22` 权重，在一张 A100 上用同一批真实 LIBERO 样本跑旧类和 `XAMModel`。把旧类的模块接进 `XAMModel`、以及从配置构建再自己读权重，两种都测了。bfloat16 下 loss、全部梯度和采样出的动作都逐位相同，按训练器的做法开 autocast 也相同；`XAMModel` 读进来的参数和旧类逐位相同。float32 下 loss 和动作逐位相同，梯度的差别和旧类自己跑两次的差别一样大（`tests/gpu/check_real_weights.py`）。
- **LIBERO 评测**：`libero_easywam_mot_wan22` 和 `libero_xam_fastwam_wan22` 用同一份发布权重都能把 `eval_libero_single.py` 跑完。新核心自己算的 T5 文本编码和旧类逐位相同；两边拿到逐位相同的观测时，输出的动作也逐位相同（`tests/gpu/trace_libero_eval.py`）。LIBERO 的回放本身不能逐位复现：腕部相机的渲染在两次运行之间会差一个灰度级，旧类自己跑两次也一样。所以新旧对比要看成功率，不能看轨迹。

**还没有验证：**

- 另外四种结构（MoT-Joint、MoT-IDM、Unified、Hidden）在真实权重和 GPU 上的结果。
- 按完整协议跑出的基准分数。上面的 LIBERO 评测只跑了 LIBERO-Spatial 的一个任务。
- LoRA 的存取。用来测试的环境没有装 `peft`。
- Cosmos 塔。`towers/dit.py` 保留了它的分支，但还没有测试。Unified 和 Hidden 的旧类在解算器那一步前把当前画面的预测清零，用 Wan 的解算器时没有影响，换成 Cosmos 的多步解算器就有。Cosmos 版的 Unified 还要用共享的调度器。
- FLUX 还在旧类上。
- VLM 塔的实现细节：K、V 头数和动作塔的对齐、Qwen3-VL 把视觉特征注入前几层的做法，已在第 11 节定下。动作塔的位置要不要接在提示词之后，还没有定。

## 10. 未来信号和无动作样本

这两项加在核心上，没有改动上面任何一种结构的结果：不写信号时参数名、损失和采样都和原来一样，原有的对齐测试全部通过。用法见 [未来信号的说明](../instructions/config/signals_zh.md)。

### 未来信号

未来信号是 `losses` 里类型为 `feature` 或 `pixel` 的一项：从某一路的 token 预测一个由未来帧算出的目标。

```text
losses:
  - {stream: action, type: flow}
  - {stream: future, type: flow}
  - {stream: obs, type: feature, target: future_frames, frames: [-1], encoder: ./checkpoints/dinov2-small, weight: 0.5}
```

- **目标**（`signals/targets.py`）：把画面变成一组实数 token。`feature` 用冻结的视觉编码器，`pixel` 用低分辨率的画面本身。冻结的编码器放在普通列表里，不进参数表，不进权重，第一批数据到来时才加载。
- **预测头**（`signals/predictors.py`）：一组可学习的查询，用交叉注意力读这一路的 token。它只需要 token 和宽度，所以在视频塔和以后的 VLM 塔上是同一个模块。
- **接入点**：`training_loss` 里各塔跑完之后，按 `TowerState.lengths` 从所在塔的序列里切出这一路的 token，交给信号。补齐的帧不计入损失。
- **存取**：预测头存在权重的 `signals` 下。没有这一项的旧权重照常读取，预测头保持初始值。
- **训练器**：预测头和 `dit` 一起训练；日志里每个信号多两项，`loss_<名字>` 和 `weighted_loss_<名字>`。

配置检查新增一条：**预测读不到自己的目标**。`ModelSpec.visible(mode)` 沿读取表求出每一路能间接读到的所有路（读别的塔特征的塔，算作读到那座塔的所有路）。信号所在的路如果能到达数据里含目标的路，就报 `leak`，不管那一路带不带噪。这条检查也说明了各结构的差别：FastWAM 的动作路读不到未来，可以挂信号；MoT-Joint 和 Hidden 的动作路读得到，不行；Unified 里当前画面读状态 token、状态 token 读未来，所以没有一路可以挂。要做表征对齐（在带噪的未来 token 上对齐干净特征），写 `may_see_target: true` 跳过这条检查。

### 无动作样本

数据集按 episode 决定哪些保留动作（`data/action_labels.py`：按比例抽，或由文件列出），其余 episode 的样本带 `has_action: False`。`training_loss` 对这些样本：动作换成零，`action_is_pad` 全部置真，所以动作损失不计入它们，标签也不会漏进模型；动作损失改为在有标签的样本上取平均。视频损失和各个信号在所有样本上照常训练。

前提是：仍在这类样本上训练的损失，都读不到动作那一路。`ModelSpec.check_action_free()` 用同一个 `visible` 来判断，第一次遇到无标签样本时检查一次。FastWAM、MoT-Joint、MoT-IDM、Hidden 满足；Unified 和 predict_mix 的未来视频读动作，不满足，会报 `action_free`。它们需要的是一种没有动作路的训练方式，再按批分配样本，这一步还没做。

### 核对到什么程度

`tests/test_signals.py`（CPU，很小的随机塔）：上面两条检查在五种结构上的结果；信号损失等于总损失的增量，梯度传回视频塔；补齐的帧和 `frames` 的选择；权重存取；训练器会训练并记录信号；有无信号时采样出的动作逐位相同；无动作样本不改变视频损失和信号损失，被扣下的动作改了也不影响结果，整批都没有动作时动作塔的梯度为零。

在一张 GPU 上用真实权重，`jam_wan22` 以及深度和光流两种目标各在 LIBERO 上训练了几十步，用的是真实的冻结模型。

**还没有验证：** 完整的训练；数据集的 `action_label_*` 选项在真实数据上的行为；信号对成功率有没有帮助。同一个信号挂在两类骨干上，见第 11 节。

## 11. 视觉语言塔

`towers/vlm.py` 把 Qwen3-VL 做成一个塔，第 4 节的 `vla` 和 `jam` 两个例子因此可以构建、训练和出动作。视频结构没有变：参数名、损失和采样都和原来一样，之前的测试全部通过。用法见 [Qwen3-VL 指南](../instructions/backbone/qwen3_vl_zh.md)。

### 塔里有什么

一路 token，`data: [first_frame, instruction]`。排列方式就是模型自己的对话格式：图像之前的 token、图像 token、图像之后的 token，指令在最后这一段里。

```text
<|im_start|>user\n<|vision_start|> 图像 token <|vision_end|>{指令}<|im_end|>\n<|im_start|>assistant\n
```

- **图像。** 用的是视频塔拿到的同一帧（[-1, 1]，两个相机横向拼接，224 × 448），按原尺寸切成 patch，得到 98 个 token。没有调用官方的图像处理器，这个尺寸下两者给出的 patch 相同。
- **指令。** 数据集和评测器会把任务套进一句为视频描述写的话里。塔会去掉这句话，只留任务本身。
- **位置。** Qwen3-VL 给每个 token 三个位置（时间、行、列）。文本在三个上一起递增，图像 token 取自己的行和列，图像之后的文本从目前最大的位置接着数。
- **一层分两半。** `qkv` 做归一化、投影、旋转，并把每个 key/value 头复制给它服务的 query 头（16 个 query 头，8 个 key 头）。`finish` 加上注意力输出和 MLP，并在前三层之后各加上视觉编码器更深一层的图像特征，和模型本身的做法一致。
- **作为特征被读。** `context: [{from: vlm, layer: k}]` 读第 `k` 层的输出。最后一层在模型的最终归一化之后读，和模型自己的输出一致。

### core 增加了什么

- **补齐的样本。** 指令长短不一，所以这一路在右侧补齐，塔标明哪些 token 是真的（`TowerState.valid`，`[B, S]`）。联合注意力、推理时缓存的 key、切断梯度的读取、通过 cross-attention 读的特征、信号的预测头，都按样本跳过补齐的 token。不补齐的塔返回 `None`，行为和原来一样。
- **没有文本编码器。** 带 `takes_instruction` 的塔把指令当作自己的 token 来读。这时 `encode_prompt` 返回指令 token 的 embedding 和掩码，评测器按提示词缓存它们，和缓存文本编码器的输出完全一样。数据集设 `text_embedding_cache_dir: null` 时，样本里没有 `context`。
- **token 宽度。** 每个塔给出 `token_dim`。信号原来用"头数 × 头宽"，这对 Wan2.2 和 Qwen3-VL-2B 恰好等于 token 宽度，对动作塔不成立。
- **权重文件。** 塔不全是扩散 transformer 时，各塔参与训练的部分按名字存在 `dit` 下。冻结的语言塔没有这样的部分，所以既不训练也不保存，权重文件里只有动作塔。
- **每个塔自己的学习率。** 在塔上写 `lr_scale: 0.1`，它就以全局学习率的十分之一训练，单独一个优化器分组，跟随同一个调度。
- **推理时的切断读取。** `grad: false` 只影响梯度，所以不算梯度时每一行都走普通路径，提示词照样缓存。
- **构建。** `build_model` 按 `kind` 加载语言塔。和它共享注意力的动作塔取它的层数和头（28 层，16 个头，头宽 128）。只读某一层的动作塔保持自己配置里的形状，并得到一个从语言塔宽度出发的投影层。

### 配置

| 配置 | 语言塔 | 动作怎么读它 | 损失 |
| --- | --- | --- | --- |
| `vla_qwen3vl` | 冻结 | 每一层共享注意力 | 动作 |
| `vla_layer_qwen3vl` | 冻结 | cross-attention 到第 11 层 | 动作 |
| `action_only_qwen3vl` | 训练，`lr_scale: 0.1` | 每一层共享注意力 | 动作 |
| `jam_qwen3vl` | 训练，`lr_scale: 0.1` | 每一层共享注意力 | 动作，外加从提示词 token 预测未来帧的特征 |

`jam_qwen3vl` 等于 `action_only_qwen3vl` 加一项损失，这项损失就是 `jam_wan22` 的那一项，只是从提示词而不是当前帧读出。这样同一个信号可以在语言骨干和视频骨干上比较。信号挂在冻结的塔上只会训练预测头本身，所以信号的对照基线是训练语言塔的 `action_only_qwen3vl`，而不是 `vla_qwen3vl`。

有三处和这些配置所对应的原系统不同，每处都只需改一行：提示词是因果的（π0 的前缀是双向的）；状态 token 会读动作（EasyWAM 的约定，π0 不读）；动作塔的位置从零开始、用自己的编码，而不是接在提示词之后。

### 核对到什么程度

`tests/test_vlm_tower.py`（CPU，三层的随机 Qwen3-VL，key 头比 query 头少）：逐层循环无论整层跑还是分两半跑，都得到被包装模型的最后一层隐状态，保留下来的 key 和 value 等于模型自己的缓存；位置等于模型的，patch 等于图像处理器的；提示词排列就是发布的对话模板；从磁盘加载后权重就是保存的权重；VLA 能训练、能出动作；冻结的语言塔既不训练也不保存，训练的语言塔两者都有；补齐不改变一个样本的损失和动作，共享注意力和只读一层两种读法都如此，去掉掩码则会改变；出动作时语言塔只跑一次；切断的读取数值不变、梯度被挡住；挂在提示词上的信号会训练语言塔、不读补齐的 token、不影响出动作；塔可以用自己的学习率训练；训练器能训练、保存、再加载。

`tests/gpu/check_qwen3vl.py`（一张 H100，发布的 Qwen3-VL-2B-Instruct）：token id 和图像网格与发布的处理器相同，patch 相差 6e-8，最后一层隐状态在 float32 和 bfloat16 下都和模型自己的前向完全相等。在同一张卡上，四个配置各在 LIBERO 上以批大小 16 训练了 40 步（每步 0.2 到 0.3 秒），多卡启动脚本在单卡上跑通了 `action_only_qwen3vl`，一个 40 步的权重走完了 LIBERO 评测。

**还没有验证：** 四个配置中任何一个的完整训练和成功率；多卡训练；语言塔上的 LoRA；语言塔和视频塔并存。
