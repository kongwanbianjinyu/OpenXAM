# Qwen3-VL-2B 骨干

[English](qwen3_vl.md) | [骨干索引](README_zh.md) | [设计说明](../../design/multi_tower_core_zh.md#11-视觉语言塔) | [返回项目 README](../../../README_zh.md)

Qwen3-VL-2B 是多塔 core 上的视觉语言骨干：语言塔读当前帧和指令，动作塔读语言塔。通过 `libero_xam_*_qwen3vl` 这几个 task 运行。默认路径在 `configs/model/backbone/qwen3_vl.yaml`。

## 准备模型权重

```bash
mkdir -p checkpoints
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct \
  --local-dir checkpoints/Qwen3-VL-2B-Instruct
```

不需要别的准备。动作塔从随机权重开始，所以没有 ActionDiT 文件要生成；语言塔自己读指令，所以没有文本 embedding 要预先计算。

## 选择模型

| Task | 语言塔 | 动作塔怎么读它 | 额外的损失 |
| --- | --- | --- | --- |
| `libero_xam_vla_qwen3vl` | 冻结 | 每一层和它共享注意力（π0 式） | |
| `libero_xam_vla_layer_qwen3vl` | 冻结 | cross-attention 到它的第 11 层（GR00T 式） | |
| `libero_xam_action_only_qwen3vl` | 以十分之一的学习率训练 | 每一层共享注意力 | |
| `libero_xam_jam_qwen3vl` | 以十分之一的学习率训练 | 每一层共享注意力 | 从提示词 token 预测未来帧的特征 |

模型文件是 `configs/xam/<name>.yaml`。其中三个设置最重要：

- `towers.vlm.train`：`frozen` 或 `full`。冻结的语言塔不训练，也不写进权重文件。
- `towers.vlm.lr_scale`：语言塔的学习率是全局学习率的多少倍。用 DeepSpeed 训练时需要 `lr_scheduler_type: cosine`。
- `towers.action.context: [{from: vlm, layer: k}]`：通过 cross-attention 读某一层，而不是共享注意力。层从零数起，27 是最后一层。

要在这个骨干上比较某个未来信号，请和 `action_only_qwen3vl` 比，它用同样的方式训练语言塔。信号挂在冻结的塔上只会训练它自己的预测头。[信号指南](../config/signals_zh.md) 里的每种信号都可以挂在 `prompt` 这一路上。

## 训练

```bash
# 单卡，做短检查
python scripts/train.py task=libero_xam_vla_qwen3vl max_steps=40

# 多卡
NPROC_PER_NODE=4 bash scripts/train_zero1.sh task=libero_xam_action_only_qwen3vl
```

这些 task 设了 `data.train.text_embedding_cache_dir: null`，样本里带的是指令文本，没有文本编码器的输出。它们还设了 `eval_every: 0`：训练中的评估会生成未来视频，这些模型不做这件事。

## 评测

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_xam_vla_qwen3vl \
  ckpt=<path/to/checkpoint.pt>
```

评测器不需要改动：模型的 `encode_prompt` 返回指令 token 的 embedding，评测器按提示词缓存它们，和缓存文本编码器的输出一样。

## 塔怎么处理输入

- **图像。** 用的是视频骨干拿到的同一帧：两个相机横向拼接，224 × 448。按这个尺寸切成 16 像素的 patch，Qwen3-VL 再两两合并成 98 个 token。两条边都必须是 32 的倍数。
- **指令。** 任务本身，按 Qwen 的对话格式放在图像之后。数据集和评测器为视频模型套在任务外面的那句话会被去掉。
- **补齐。** 一个 batch 里指令长短不一。短的在右侧补齐，补齐的 token 不会被任何地方读到。

## 检查安装

```bash
python tests/test_vlm_tower.py            # CPU，很小的随机模型，不需要权重
python tests/gpu/check_qwen3vl.py         # 用发布的权重对比塔，单卡
```

第二个脚本把塔和发布的模型及处理器对比：token id、patch，以及 float32 和 bfloat16 下的最后一层隐状态。

## 加载权重

发布的文件里存的是生成模型，权重名都在 `model.` 之下。如果按不带头的 `Qwen3VLModel` 加载，没有一个名字能对上，所有权重都停在随机初始化，而且只有一条警告。`load_qwen3_vl` 加载生成模型、保留它的主体，并在有任何权重没有被设置时报错。
