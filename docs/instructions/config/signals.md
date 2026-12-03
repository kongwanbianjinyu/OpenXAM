# Future Signals and Action-Free Video

[中文](signals_zh.md) | [Configuration index](README.md) | [Back to README](../../../README.md)

A future signal is a quantity of the future that a model is trained to predict from the tokens of one stream: the features of a later frame, its pixels, its depth, or the optical flow into it. It is one entry under `losses` in a model spec (`configs/xam/*.yaml`). Together with the towers, the action labels and the inference program, it is one of the four things a comparison can vary while the rest stays fixed:

| Axis | Where it is set |
| --- | --- |
| Backbone | `towers` in the spec |
| Future signal | a `feature`, `pixel`, `depth` or `optical_flow` entry under `losses` |
| Share of demonstrations with actions | `action_label_fraction` or `action_label_file` of the dataset |
| Inference budget | the `infer` program and its `steps` |

## Add a signal

`configs/xam/fastwam_future_wan22.yaml` is FastWAM with one signal: the tokens of the current frame predict the DINOv2 features of the last frame of the clip.

```yaml
losses:
  - {stream: action, type: flow, weight: 1.0}
  - {stream: future, type: flow, weight: 1.0}
  - stream: obs                # the tokens the prediction is read from
    type: feature              # patch features from a frozen encoder
    name: future_dino
    target: future_frames
    frames: [-1]               # the last frame of the clip
    encoder: ./checkpoints/dinov2-small
    grid: 4
    metric: cosine
    weight: 0.5
    training_only: true
```

```bash
python scripts/train.py task=libero_xam_fastwam_future_wan22
```

The loss is logged as `loss_future_dino` and `weighted_loss_future_dino`. Inference does not change: the predictor is used in training only.

Three more configs on the same backbone differ from each other in one place, so they can be compared directly:

| Config | Task | What the future does in training |
| --- | --- | --- |
| `action_only_wan22` | `libero_xam_action_only_wan22` | Nothing. The future is absent (`absent: [future]`) and the action loss stands alone |
| `jam_wan22` | `libero_xam_jam_wan22` | The signal above is added to `action_only_wan22`. The video tower never generates the future |
| `fastwam_wan22` | `libero_xam_fastwam_wan22` | The video tower generates it, and no signal is added |

The first two tasks set `eval_every: 0`, because evaluation during training generates the future video.

| Option | Meaning | Default |
| --- | --- | --- |
| `stream` | The stream whose tokens the prediction is read from | required |
| `type` | `feature`: patch features of a frozen vision encoder. `pixel`: the frame at low resolution, no extra model. `depth`: depth from a frozen monocular estimator. `optical_flow`: flow from a frozen RAFT model | required |
| `target` | `future_frames`: the quantity of later frames. `first_frame`: the same quantity of the current frame, as a control for whether the future is what helps | required |
| `frames` | With `future_frames`, the frames of the clip to predict. 1 is the first frame after the current one, -1 the last | `[-1]` |
| `name` | Name in the logs and in checkpoints | `<type>_<stream>` |
| `weight` | Multiplier in the total loss | 1.0 |
| `metric` | `mse`, `cosine` or `smooth_l1` | `mse` |
| `normalize_target` | Standardize each target token over its channels | `false` |
| `layer` | The layer of the tower whose output the head reads, counted from 0 | the last layer |
| `head` | `query`: learned queries, one per target token, read the stream's tokens. `tokenwise`: every token of the stream predicts the target token at its place, as in JAM; the target then needs the stream's token grid | `query` |
| `predictor` | `{dim, depth, heads, dropout}` of the head; `tokenwise` also takes `ffn_dim` | `{512, 2, 8, 0.0}` for `query` |
| `grid` | Target tokens per frame are `grid × grid` | 4 (`feature`), 8 (others) |
| `encoder` | `feature`: path or Hugging Face id of the encoder, such as DINOv2 or SigLIP | required |
| `estimator` | `depth`: path or Hugging Face id of a depth model, such as Depth Anything V2. `optical_flow`: path of a torchvision RAFT checkpoint | required |
| `image_size` | Side the frame, or each view, is resized to for the frozen model | the encoder's (`feature`), 518 (`depth`), 224 (`optical_flow`) |
| `patch` | `pixel`, `depth`, `optical_flow`: side of one patch of the low-resolution map | 4 |
| `views` | `depth`, `optical_flow`: cameras placed side by side in a frame. Each is processed on its own | 1 |
| `reference` | `optical_flow`: `previous` measures flow from the frame before the chosen one, the motion at that time. `current` measures it from the current frame | `previous` |
| `model`, `iterations`, `unit` | `optical_flow`: `raft_large` or `raft_small`, its refinement steps, and the share of the image side that counts as a flow of 1 | `raft_large`, 12, 0.05 |

Depth has no absolute scale, so each depth map is shifted to zero median and scaled to unit standard deviation before it becomes the target. Signals differ in the size of their loss: after a few dozen steps on LIBERO, the depth loss is near 1, the optical-flow loss near 0.5 and the cosine loss on DINOv2 features near 0.4. The same `weight` is therefore a similar push for each, not an identical one.

The frozen encoder is not trained and is not written into checkpoints. It is loaded when the first training batch arrives.

## Which stream to read

A prediction must not read its target. The spec check follows the read table through every training mode, and refuses a signal whose stream can reach a stream that holds the future frames, noisy or not. For the shipped structures:

| Structure | Streams a signal may read |
| --- | --- |
| FastWAM | `obs`, `action`, `state` |
| MoT-Joint | `obs` |
| MoT-IDM | `obs`, `obs_c` |
| Hidden | `obs` |
| Unified | none: the current frame reads the state token, which reads the future |

The signal sees a tower only through the tokens of that stream. The same entry therefore attaches to the prompt stream of a vision-language tower, with the same target and the same predictor, once that tower exists.

To align tokens that hold the noisy target with its clean features instead, as representation alignment does, set `may_see_target: true`.

## Train with action-free video

Mark part of the demonstrations as action-free in the dataset config:

```bash
python scripts/train.py task=libero_xam_fastwam_future_wan22 data.train.action_label_fraction=0.2
```

| Option | Meaning |
| --- | --- |
| `action_label_fraction`, `action_label_seed` | Keep the actions of this share of the episodes of each dataset, drawn once with the seed |
| `action_label_file` | List the labeled episodes instead: `{"<dataset>": [episode ids]}`, for splits balanced over tasks. A dataset is named by its directory or by the last part of it |

A sample of an unlabeled episode carries `has_action: False`. The model replaces its actions by zeros and leaves it out of the action loss, which is averaged over the labeled samples of the batch. All other losses, the video loss and the signals, train on every sample.

This is valid only if no loss that still trains on such a sample can see the action stream. FastWAM, MoT-Joint, MoT-IDM and Hidden qualify. Unified and `predict_mix` do not, because their future reads the action; training them on a batch with an unlabeled sample raises an error that names the read.

## Inference budget

The `infer` section of a spec names the programs a model can run and their steps, for example `act` (denoise the action only) and `act_and_imagine` (denoise the future with it). `eval_num_inference_steps` sets the number of steps at evaluation. A signal with `training_only: true` adds nothing to any of them.

## Add a target

A target turns frames into tokens. Write a class and register it under a loss type:

```python
# src/openxam/signals/targets.py
class DepthTarget:
    def __init__(self, model: str, grid: int = 8):
        self.tokens_per_frame = grid * grid
        self.token_dim = 1
        ...

    @torch.no_grad()
    def __call__(self, frames):          # [N, 3, H, W] in [-1, 1]
        ...
        return tokens                    # [N, tokens_per_frame, token_dim]

# src/openxam/signals/signal.py
TARGETS = {FEATURE: VisionFeatureTarget, PIXEL: PixelPatchTarget, DEPTH: DepthTarget}
```

Add the type to `LOSS_TYPES` and `SIGNAL_LOSSES` in `src/openxam/core/spec.py`, so that a spec can still be checked without PyTorch. The constructor arguments become the options of the loss entry; a misspelt option is refused with the accepted ones listed. Keep a pretrained model frozen and in a plain list, as `VisionFeatureTarget` does.

## What has been checked

`python tests/test_signals.py` runs on CPU with small random towers: the checks above, the loss and its gradient, padded frames, checkpoints, the trainer, unchanged inference, and action-free samples. Not yet run: a real backbone on a GPU, and the dataset options on real data.
