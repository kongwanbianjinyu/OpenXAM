"""Future signals and action-free samples on the multi-tower core.

Tiny random towers, as in ``test_parity_mot.py``. Needs PyTorch, but no GPU, weights or data:

    python tests/test_signals.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_parity_mot as tiny  # noqa: E402  (also puts src on the path and stands in for peft)

from openxam.core.build import build_model  # noqa: E402
from openxam.core.spec import ModelSpec, SpecError  # noqa: E402
from openxam.data.action_labels import ActionLabels  # noqa: E402
from openxam.model.backbone.contract import BackboneComponents  # noqa: E402
from openxam.signals import FutureSignal, register_target  # noqa: E402
from openxam.trainer import EasyWAMTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDICTOR = {"dim": 16, "depth": 1, "heads": 2}
PIXEL = {"stream": "obs", "type": "pixel", "target": "future_frames", "grid": 2, "patch": 2, "weight": 0.5,
         "predictor": PREDICTOR}


def config(name: str = "fastwam_wan22", *signals: dict, **changes) -> dict:
    raw = yaml.safe_load((ROOT / "configs" / "xam" / f"{name}.yaml").read_text())
    raw["losses"] = [*raw["losses"], *copy.deepcopy(signals)]
    raw.update(changes)
    return raw


def spec(name: str = "fastwam_wan22", *signals: dict, **changes) -> ModelSpec:
    return ModelSpec.from_dict(config(name, *signals, **changes))


def model(*signals: dict, name: str = "fastwam_wan22"):
    return tiny.built(spec(name, *signals))


def unified():
    """The single-tower model, in which the future reads the action."""
    video, _, vae = tiny.tiny_modules(0, layers=2)
    components = BackboneComponents("wan22", video, vae, None, None, tiny.TEXT_DIM)
    with mock.patch("openxam.core.build.load_easywam_backbone", return_value=components):
        return build_model(
            spec("unified_wan22"),
            backbone={"name": "wan22"},
            action_dit_config=None,
            action_dim=tiny.ACTION_DIM,
            state_dim=tiny.STATE_DIM,
            projector_hidden_dim=8,
            model_variant="unified",
            device="cpu",
            torch_dtype=torch.float32,
        )


def codes(raw: ModelSpec) -> list:
    return [problem.code for problem in raw.check()]


# ---- the spec ----


def test_a_signal_on_the_current_frame_is_accepted() -> None:
    assert spec("fastwam_wan22", PIXEL).check() == []
    assert ModelSpec.load(ROOT / "configs" / "xam" / "fastwam_future_wan22.yaml").losses[-1].label == "future_dino"


def test_a_prediction_must_not_see_its_target() -> None:
    # The future stream holds the future frames, noisy or not.
    assert "leak" in codes(spec("fastwam_wan22", {**PIXEL, "stream": "future"}))
    # FastWAM's action reads only the current frame; MoT-Joint's action reads the future.
    assert spec("fastwam_wan22", {**PIXEL, "stream": "action"}).check() == []
    assert "leak" in codes(spec("mot_joint_wan22", {**PIXEL, "stream": "action"}))
    # Hidden's action tower reads the video tower's features, which include the future.
    assert "leak" in codes(spec("hidden_wan22", {**PIXEL, "stream": "action"}))
    # Aligning tokens that hold the noisy target is allowed when asked for.
    assert spec("fastwam_wan22", {**PIXEL, "stream": "future", "may_see_target": True}).check() == []


def test_seeing_follows_reads_through_several_streams() -> None:
    raw = spec("mot_joint_wan22")
    seen = raw.visible(raw.train[0])
    assert seen["obs"] == {"obs"}
    assert seen["future"] == {"obs", "future"}
    assert seen["action"] == {"obs", "future", "action", "state"}
    hidden = spec("hidden_wan22")
    assert "future" in hidden.visible(hidden.train[0])["action"]


def test_signal_entries_are_checked() -> None:
    assert "loss" in codes(spec("fastwam_wan22", {"stream": "obs", "type": "pixel"}))  # no target
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "target": "past_frames"}))
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "frames": [0]}))  # the current frame is no future
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "frames": []}))
    assert "signal" in codes(spec("fastwam_wan22", {"stream": "obs", "type": "feature", "target": "future_frames"}))
    assert "signal" in codes(spec("fastwam_wan22", PIXEL, PIXEL))  # same name twice
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "name": "goal.image"}))
    assert spec("fastwam_wan22", PIXEL, {**PIXEL, "name": "goal"}).check() == []
    try:
        model({**PIXEL, "gird": 2})
    except SpecError as error:
        assert "unknown options ['gird']" in str(error)
    else:
        raise AssertionError("a misspelt option must be refused")


def test_action_free_needs_the_future_not_to_read_the_action() -> None:
    assert spec("fastwam_wan22").check_action_free() == []
    assert spec("mot_joint_wan22").check_action_free() == []
    assert spec("hidden_wan22").check_action_free() == []
    assert [problem.code for problem in spec("unified_wan22").check_action_free()] == ["action_free"]


# ---- training ----


def test_signal_adds_a_weighted_loss() -> None:
    plain, signal = model(), model(PIXEL)
    signal.dit.load_state_dict(plain.dit.state_dict())
    sample = tiny.batch()
    base, base_logs, _ = tiny.run_training(plain, sample)
    loss, logs, _ = tiny.run_training(signal, sample)
    assert set(logs) - set(base_logs) == {"loss_pixel_obs", "weighted_loss_pixel_obs"}
    assert torch.allclose(logs["weighted_loss_pixel_obs"], 0.5 * logs["loss_pixel_obs"])
    assert torch.allclose(loss, base + logs["weighted_loss_pixel_obs"], atol=1e-6)


def test_signal_trains_the_tower_it_reads() -> None:
    net = model(PIXEL)
    net.train()
    torch.manual_seed(0)
    _, logs = net.training_loss(tiny.batch())
    value = net.signals["pixel_obs"](*_signal_inputs(net, tiny.batch()))
    video = [p for p in net.video_dit.parameters() if p.requires_grad]
    grads = torch.autograd.grad(value, video, allow_unused=True)
    assert any(grad is not None and bool(grad.abs().sum() > 0) for grad in grads)
    assert torch.isfinite(logs["loss_pixel_obs"])


def _signal_inputs(net, sample):
    """The current-frame tokens of the video tower for one batch, with gradients."""
    plan = net.train_plans[net.mode_names[0]]
    towers = net._towers_of(plan.active_towers)
    text = net._training_context(sample)
    batches = {name: tower.prepare(sample) for name, tower in towers.items()}
    timesteps: dict = {}
    for name, tower in towers.items():
        tower.add_noise(batches[name], plan, timesteps)
    from openxam.core.driver import attention_structure, run_layers

    states = {name: towers[name].embed(batches[name], text) for name in plan.groups[0]}
    segments, mask = attention_structure(plan, states, net.device)
    tokens, _, _ = run_layers(net._towers_of(plan.groups[0]), states, mask, segments, capture=plan.captures(plan.groups[0]))
    read = net._stream_tokens(plan, "video", "obs", tokens["video"], states["video"])
    return read, sample["video"], sample.get("image_is_pad")


def test_stream_tokens_are_cut_at_the_streams_place() -> None:
    net = model(PIXEL)
    net.train()
    read, _, _ = _signal_inputs(net, tiny.batch())
    plan = net.train_plans[net.mode_names[0]]
    assert read.shape[0] == 2 and read.shape[2] == net.towers["video"].num_heads * net.towers["video"].head_dim
    try:
        net._stream_tokens(plan, "video", "action", read, type("S", (), {"lengths": {}})())
    except ValueError:
        pass
    else:
        raise AssertionError("a stream of another tower has no tokens here")


def test_padded_target_frames_are_left_out() -> None:
    signal = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", PIXEL)).losses[-1], hidden_dim=8)
    tokens = torch.randn(2, 5, 8)
    video = torch.rand(2, 3, tiny.FRAMES, 32, 32) * 2 - 1
    pad = torch.zeros(2, tiny.FRAMES, dtype=torch.bool)
    pad[1, -1] = True
    both = signal(tokens, video)
    first_only = signal(tokens[:1], video[:1])
    assert torch.allclose(signal(tokens, video, pad), first_only, atol=1e-6)
    assert not torch.allclose(both, first_only)
    pad[:, -1] = True
    assert signal(tokens, video, pad).item() == 0.0


def test_frames_choose_the_target() -> None:
    last = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", PIXEL)).losses[-1], hidden_dim=8)
    two = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", {**PIXEL, "frames": [1, -1]})).losses[-1], 8)
    assert two.predictor.queries.shape[0] == 2 * last.predictor.queries.shape[0]
    video = torch.rand(1, 3, tiny.FRAMES, 32, 32) * 2 - 1
    target = last.target(video[:, :, -1])
    changed = video.clone()
    changed[:, :, 1:-1] = 0.0  # frames that are not predicted do not matter
    tokens = torch.randn(1, 5, 8)
    assert torch.equal(last(tokens, video), last(tokens, changed))
    assert target.shape == (1, 4, 12)


def test_metrics() -> None:
    for metric in ("mse", "cosine", "smooth_l1"):
        entry = {**PIXEL, "metric": metric, "normalize_target": True}
        signal = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", entry)).losses[-1], hidden_dim=8)
        value = signal(torch.randn(2, 5, 8), torch.rand(2, 3, tiny.FRAMES, 32, 32) * 2 - 1)
        assert value.ndim == 0 and torch.isfinite(value), metric
    try:
        FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", {**PIXEL, "metric": "l3"})).losses[-1], hidden_dim=8)
    except SpecError as error:
        assert "unknown metric" in str(error)
    else:
        raise AssertionError("an unknown metric must be refused")


def test_feature_target_with_a_local_encoder() -> None:
    from transformers import ViTConfig, ViTImageProcessor, ViTModel

    with tempfile.TemporaryDirectory() as folder:
        vit = ViTConfig(hidden_size=24, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                        image_size=32, patch_size=8)
        ViTModel(vit).save_pretrained(folder)
        ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
        entry = {"stream": "obs", "type": "feature", "target": "future_frames", "encoder": folder, "grid": 2,
                 "metric": "cosine", "predictor": PREDICTOR}
        net = model(entry)
        signal = net.signals["feature_obs"]
        assert signal.target._frozen == []  # the encoder loads with the first batch
        loss, logs, _ = tiny.run_training(net, tiny.batch())
        assert torch.isfinite(logs["loss_feature_obs"]) and torch.isfinite(loss)
        assert len(signal.target._frozen) == 3
        assert not any("target" in key for key in net.signals.state_dict())  # the frozen encoder is not saved


def test_a_new_target_is_one_class() -> None:
    class Brightness:
        """Mean brightness of the future frame."""

        tokens_per_frame, token_dim = 1, 1

        def __init__(self, scale: float = 1.0):
            self.scale = scale

        def __call__(self, frames):
            return frames.float().mean(dim=(1, 2, 3)).view(-1, 1, 1) * self.scale

    register_target("pixel", Brightness)
    try:
        entry = {"stream": "obs", "type": "pixel", "target": "future_frames", "scale": 2.0, "predictor": PREDICTOR}
        signal = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", entry)).losses[-1], hidden_dim=8)
        assert signal.predictor.queries.shape[0] == 1
        assert torch.isfinite(signal(torch.randn(2, 5, 8), torch.rand(2, 3, tiny.FRAMES, 32, 32)))
    finally:
        from openxam.signals.targets import PixelPatchTarget

        register_target("pixel", PixelPatchTarget)


def test_depth_target_with_a_local_estimator() -> None:
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config, DPTImageProcessor

    # A very small estimator with random weights can come out constant, and then the last check
    # below has nothing to see. A fixed seed gives one that responds to its input.
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as folder:
        backbone = Dinov2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, image_size=28,
                                patch_size=14, out_features=["stage1", "stage2"], reshape_hidden_states=False)
        estimator = DepthAnythingConfig(backbone_config=backbone, patch_size=14, reassemble_hidden_size=16,
                                        reassemble_factors=[1, 0.5], neck_hidden_sizes=[8, 8], fusion_hidden_size=8,
                                        head_hidden_size=4)
        DepthAnythingForDepthEstimation(estimator).save_pretrained(folder)
        DPTImageProcessor().save_pretrained(folder)
        entry = {"stream": "obs", "type": "depth", "target": "future_frames", "estimator": folder, "views": 2,
                 "grid": 2, "patch": 2, "image_size": 28, "predictor": PREDICTOR}
        net = model(entry)
        signal = net.signals["depth_obs"]
        assert signal.target._frozen == []  # the estimator loads with the first batch
        loss, logs, _ = tiny.run_training(net, tiny.batch())
        assert torch.isfinite(logs["loss_depth_obs"]) and torch.isfinite(loss)
        assert not any("target" in key for key in net.signals.state_dict())  # the frozen estimator is not saved
        tokens = signal.target(torch.rand(3, 3, 32, 32) * 2 - 1)
        assert tokens.shape == (3, 4, 4)
        # Depth has no scale: each view is centred on its median before the patches are cut.
        frames = torch.rand(2, 3, 32, 32) * 2 - 1
        left = signal.target(torch.cat([frames[:, :, :, :16], frames[:, :, :, :16]], dim=-1))
        other = signal.target(torch.cat([frames[:, :, :, :16], -frames[:, :, :, :16]], dim=-1))
        # With a 2 x 2 grid the left view is the first column: tokens 0 and 2. The other view does not change it.
        assert torch.allclose(left[:, [0, 2]], other[:, [0, 2]], atol=1e-5)
        assert not torch.allclose(left[:, [1, 3]], other[:, [1, 3]], atol=1e-5)


def test_optical_flow_target_with_local_weights() -> None:
    from torchvision.models.optical_flow import raft_small

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "raft.pth")
        torch.manual_seed(0)
        torch.save(raft_small(weights=None).state_dict(), path)
        entry = {"stream": "obs", "type": "optical_flow", "target": "future_frames", "estimator": path,
                 "model": "raft_small", "grid": 2, "patch": 2, "image_size": 128, "iterations": 2,
                 "predictor": PREDICTOR}
        net = model(entry)
        signal = net.signals["optical_flow_obs"]
        assert signal.target.token_dim == 8 and signal.target._frozen == []
        loss, logs, _ = tiny.run_training(net, tiny.batch())
        assert torch.isfinite(logs["loss_optical_flow_obs"]) and torch.isfinite(loss)
        assert not any("target" in key for key in net.signals.state_dict())
        later, earlier = torch.rand(2, 3, 32, 32) * 2 - 1, torch.rand(2, 3, 32, 32) * 2 - 1
        assert signal.target(later, earlier).shape == (2, 4, 8)
        assert not torch.allclose(signal.target(later, earlier), signal.target(later, later))


def test_a_target_measured_against_an_earlier_frame() -> None:
    """Optical flow starts from the frame before the chosen one, or from the current frame."""

    class Difference:
        tokens_per_frame, token_dim = 1, 1

        def __init__(self, reference: str = "previous"):
            self.reference = reference

        def __call__(self, frames, earlier):
            return (frames - earlier).float().mean(dim=(1, 2, 3)).view(-1, 1, 1)

    register_target("pixel", Difference)
    try:
        video = torch.zeros(1, 3, tiny.FRAMES, 8, 8)
        for index in range(tiny.FRAMES):
            video[:, :, index] = float(index * index)  # frame k is k squared everywhere
        last = tiny.FRAMES - 1
        for reference, expected in (("previous", last**2 - (last - 1) ** 2), ("current", last**2)):
            entry = {"stream": "obs", "type": "pixel", "target": "future_frames", "reference": reference,
                     "predictor": PREDICTOR}
            signal = FutureSignal(ModelSpec.from_dict(config("fastwam_wan22", entry)).losses[-1], hidden_dim=8)
            seen = []
            with mock.patch.object(signal, "_distance", lambda prediction, target: seen.append(target) or target[..., 0]):
                signal(torch.randn(1, 5, 8), video)
            assert float(seen[0]) == float(expected), reference
    finally:
        from openxam.signals.targets import PixelPatchTarget

        register_target("pixel", PixelPatchTarget)


def test_the_current_frame_can_be_the_target() -> None:
    """The control for a future signal: the same quantity of the frame the model already sees."""
    entry = {**PIXEL, "target": "first_frame", "name": "now"}
    net = model(entry)
    assert spec("fastwam_wan22", entry).losses[-1].frames == (0,)
    sample = tiny.batch()
    signal = net.signals["now"]
    seen = []
    with mock.patch.object(signal, "_distance", lambda prediction, target: seen.append(target) or target.mean(dim=-1)):
        signal(*_signal_inputs(net, sample))
    assert torch.allclose(seen[0], signal.target(sample["video"][:, :, 0]))
    # A stream may read the frame it describes, so this is not a leak; flow into the current frame is refused.
    assert codes(spec("fastwam_wan22", entry)) == []
    assert codes(spec("fastwam_wan22", {**entry, "frames": [0]})) == ["signal"]
    flow = {"stream": "obs", "type": "optical_flow", "target": "first_frame", "estimator": "x"}
    assert codes(spec("fastwam_wan22", flow)) == ["signal"]
    assert codes(spec("fastwam_wan22", {"stream": "obs", "type": "depth", "target": "future_frames"})) == ["signal"]


# ---- inference, parameters, checkpoints, trainer ----


def test_a_signal_changes_nothing_at_inference() -> None:
    plain, signal = model(), model(PIXEL)
    signal.dit.load_state_dict(plain.dit.state_dict())
    sample = tiny.batch()
    assert torch.equal(tiny.act(plain, sample), tiny.act(signal, sample))


def test_without_signals_the_parameters_are_unchanged() -> None:
    plain, signal = model(), model(PIXEL)
    extra = set(dict(signal.named_parameters())) - set(dict(plain.named_parameters()))
    assert extra and all(name.startswith("signals.pixel_obs.") for name in extra)
    assert len(plain.signals) == 0


def test_checkpoints_keep_the_signal_predictors() -> None:
    first, second, plain = model(PIXEL), model(PIXEL), model()
    with torch.no_grad():
        for parameter in first.signals.parameters():
            parameter.add_(1.0)
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "step.pt")
        first.save_checkpoint(path, step=3)
        second.load_checkpoint(path)
        for name, value in first.signals.state_dict().items():
            assert torch.equal(value, second.signals.state_dict()[name]), name
        plain.load_checkpoint(path)  # a model without the signal reads the same file
        plain.save_checkpoint(path)
        assert "signals" not in torch.load(path)
        second.load_checkpoint(path)  # and a checkpoint without signals still loads, with a warning


def test_a_model_converted_to_bfloat16_trains_its_signal() -> None:
    """The multi-GPU launcher (DeepSpeed) converts every weight to bfloat16, the predictors included."""
    old = tiny.old_model(*tiny.tiny_modules(), dtype=torch.bfloat16)
    net = tiny.new_model(old, config("fastwam_wan22", PIXEL))
    net.signals.bfloat16()
    assert next(net.signals.parameters()).dtype == torch.bfloat16
    torch.manual_seed(0)
    net.train()
    loss, logs = net.training_loss(tiny.batch())
    assert torch.isfinite(loss) and logs["loss_pixel_obs"].dtype == torch.float32
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in net.signals.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in net.towers["video"].parameters())


def test_the_trainer_trains_and_logs_the_signal() -> None:
    net = model(PIXEL)
    EasyWAMTrainer._apply_dit_only_train_mode(net)
    assert all(parameter.requires_grad for parameter in net.signals.parameters())
    assert net.signals.training

    class Holder:
        def unwrap_model(self, wrapped):
            return wrapped

    trainer = EasyWAMTrainer.__new__(EasyWAMTrainer)
    trainer.accelerator, trainer.model = Holder(), net
    keys = trainer._train_metric_keys()
    assert keys[:5] == ("loss", "loss_action", "loss_video", "weighted_loss_action", "weighted_loss_video")
    assert keys[5:] == ("loss_pixel_obs", "weighted_loss_pixel_obs")
    trainer.model = model()
    assert len(trainer._train_metric_keys()) == 5


# ---- action-free samples ----


def with_labels(sample: dict, has_action: list) -> dict:
    return {**sample, "has_action": torch.tensor(has_action)}


def test_all_labeled_is_the_usual_training() -> None:
    net = model(PIXEL)
    sample = tiny.batch()
    first = tiny.run_training(net, sample)[0]
    second = tiny.run_training(net, with_labels(sample, [True, True]))[0]
    assert torch.equal(first, second)


def test_action_free_samples_keep_the_video_and_signal_losses() -> None:
    net = model(PIXEL)
    sample = tiny.batch()
    _, full, _ = tiny.run_training(net, sample)
    _, mixed, _ = tiny.run_training(net, with_labels(sample, [True, False]))
    for name in ("loss_video", "loss_pixel_obs"):
        assert torch.equal(full[name], mixed[name]), name
    assert not torch.equal(full["loss_action"], mixed["loss_action"])


def test_action_loss_is_averaged_over_labeled_samples() -> None:
    net = model()
    sample = tiny.batch()
    # The same batch with the second sample's actions blanked by hand: its loss averages over both samples.
    by_hand = {**sample, "action": sample["action"].clone(), "action_is_pad": sample["action_is_pad"].clone()}
    by_hand["action"][1] = 0
    by_hand["action_is_pad"][1] = True
    _, over_all, _ = tiny.run_training(net, by_hand)
    _, mixed, _ = tiny.run_training(net, with_labels(sample, [True, False]))
    assert torch.allclose(mixed["loss_action"], 2 * over_all["loss_action"])
    assert torch.equal(mixed["loss_video"], over_all["loss_video"])


def test_a_batch_without_any_action_trains_only_the_video() -> None:
    net = model()
    net.train()
    torch.manual_seed(7)
    loss, logs = net.training_loss(with_labels(tiny.batch(), [False, False]))
    assert logs["loss_action"].item() == 0.0 and logs["loss_video"].item() > 0.0
    loss.backward()
    action = [parameter.grad for parameter in net.action_dit.parameters() if parameter.grad is not None]
    assert all(bool((grad == 0).all()) for grad in action)
    assert any(bool((p.grad != 0).any()) for p in net.video_dit.parameters() if p.grad is not None)


def test_a_withheld_action_is_never_read() -> None:
    net = model(PIXEL)
    sample = with_labels(tiny.batch(), [True, False])
    changed = {**sample, "action": sample["action"].clone()}
    changed["action"][1] += 5.0
    first = tiny.run_training(net, sample)[0]
    second = tiny.run_training(net, changed)[0]
    assert torch.equal(first, second)
    assert not torch.equal(sample["action"][1], torch.zeros_like(sample["action"][1]))  # the batch is not edited


def test_a_model_whose_future_reads_the_action_refuses_action_free_samples() -> None:
    net = unified()
    try:
        net.training_loss(with_labels(tiny.batch(), [True, False]))
    except SpecError as error:
        assert "action_free" in str(error)
    else:
        raise AssertionError("unified reads the action from the future stream")
    net.training_loss(with_labels(tiny.batch(), [True, True]))  # fully labeled batches still train


def test_action_labels_choose_episodes_once() -> None:
    episodes = {"data/a": list(range(20)), "data/b": list(range(10))}
    first = ActionLabels(episodes, fraction=0.25, seed=3)
    again = ActionLabels(episodes, fraction=0.25, seed=3)
    other = ActionLabels(episodes, fraction=0.25, seed=4)
    assert [len(chosen) for chosen in first.labeled] == [5, 2]  # 2.5 rounds to 2
    assert first.labeled == again.labeled and first.labeled != other.labeled
    assert sum(first.has_action(0, episode) for episode in range(20)) == 5
    assert ActionLabels.build(episodes) is None and ActionLabels.build(episodes, fraction=1.0) is None
    assert first.has_action(torch.tensor(1), torch.tensor(sorted(first.labeled[1])[0]))


def test_action_labels_from_a_file() -> None:
    episodes = {"data/a": [0, 1, 2, 3], "data/b": [0, 1]}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "split.json"
        path.write_text(json.dumps({"a": [1, 3], "data/b": []}))
        labels = ActionLabels.build(episodes, label_file=str(path))
        assert [labels.has_action(0, episode) for episode in range(4)] == [False, True, False, True]
        assert not labels.has_action(1, 0)
        path.write_text(json.dumps({"a": [9], "b": []}))
        for bad in (lambda: ActionLabels(episodes, label_file=str(path)),
                    lambda: ActionLabels({"data/c": [0]}, label_file=str(path)),
                    lambda: ActionLabels(episodes, fraction=0.5, label_file=str(path)),
                    lambda: ActionLabels(episodes, fraction=0.0)):
            try:
                bad()
            except (KeyError, ValueError):
                continue
            raise AssertionError("a wrong split must be refused")


# ---- the future left out of training ----


def _action_loss(net, sample) -> torch.Tensor:
    """The action loss with the action's noise drawn from one seed, whatever was drawn before it."""
    tower = net.towers["action"]
    draw = tower.add_noise

    def seeded(*args):
        torch.manual_seed(3)
        return draw(*args)

    net.train()
    with mock.patch.object(tower, "add_noise", seeded):
        _, logs = net.training_loss(sample)
    return logs["loss_action"]


def test_action_only_trains_the_action_loss_that_fastwam_trains() -> None:
    """In FastWAM the action reads the current frame only, so leaving the future out changes no action loss."""
    fastwam, alone = model(), model(name="action_only_wan22")
    alone.dit.load_state_dict(fastwam.dit.state_dict())
    sample = tiny.batch()
    # Without a future in training, the VAE encodes the current frame alone, as it does when acting.
    assert fastwam.towers["video"].encode_future and not alone.towers["video"].encode_future
    assert alone.towers["video"].prepare(sample)["latents"].shape[2] == 1
    assert torch.allclose(_action_loss(fastwam, sample), _action_loss(alone, sample), atol=1e-5)
    loss, logs, _ = tiny.run_training(alone, sample)
    assert set(logs) == {"loss_action", "weighted_loss_action"}
    assert torch.allclose(loss, logs["loss_action"])
    assert torch.equal(tiny.act(fastwam, sample), tiny.act(alone, sample))


def test_action_only_still_trains_the_video_tower() -> None:
    net = model(name="action_only_wan22")
    net.train()
    torch.manual_seed(0)
    loss, _ = net.training_loss(tiny.batch())
    video = [p for p in net.video_dit.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, video, allow_unused=True)
    assert any(grad is not None and bool(grad.abs().sum() > 0) for grad in grads)


def test_a_signal_needs_no_future_tokens() -> None:
    """JAM: a head predicts the future from the current frame, and the tower never sees the future."""
    plain, signal = model(name="action_only_wan22"), model(PIXEL, name="action_only_wan22")
    signal.dit.load_state_dict(plain.dit.state_dict())
    sample = tiny.batch()
    base, _, _ = tiny.run_training(plain, sample)
    loss, logs, _ = tiny.run_training(signal, sample)
    assert set(logs) == {"loss_action", "weighted_loss_action", "loss_pixel_obs", "weighted_loss_pixel_obs"}
    assert torch.allclose(loss, base + logs["weighted_loss_pixel_obs"], atol=1e-6)
    assert torch.equal(tiny.act(plain, sample), tiny.act(signal, sample))
    value = signal.signals["pixel_obs"](*_signal_inputs(signal, sample))
    video = [p for p in signal.video_dit.parameters() if p.requires_grad]
    grads = torch.autograd.grad(value, video, allow_unused=True)
    assert any(grad is not None and bool(grad.abs().sum() > 0) for grad in grads)


# ---- the layer a signal reads, and the token-wise head ----


def _signal_alone(*signals: dict) -> dict:
    """The action-only config with these signals and every other loss weighted 0, so that gradients are the signals'."""
    raw = config("action_only_wan22", *signals)
    for loss in raw["losses"]:
        if loss["type"] == "flow":
            loss["weight"] = 0.0
    return raw


def _layers_trained(net, sample) -> list:
    """For each layer of the video tower, whether the loss of this model moves its parameters."""
    net.train()
    torch.manual_seed(0)
    loss, _ = net.training_loss(sample)
    net.zero_grad()
    loss.backward()
    return [
        any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in block.parameters())
        for block in net.video_dit.blocks
    ]


def test_a_signal_reads_the_layer_it_names() -> None:
    sample = tiny.batch()
    last = tiny.built(ModelSpec.from_dict(_signal_alone(PIXEL)))
    first = tiny.built(ModelSpec.from_dict(_signal_alone({**PIXEL, "layer": 0})))
    named = tiny.built(ModelSpec.from_dict(_signal_alone({**PIXEL, "layer": 1})))
    assert _layers_trained(last, sample) == [True, True]
    assert _layers_trained(first, sample) == [True, False]  # the loss never passes through the second layer
    # Naming the last layer is the default: same weights, same loss.
    named.load_state_dict(last.state_dict())
    torch.manual_seed(0)
    default, _ = last.training_loss(sample)
    torch.manual_seed(0)
    explicit, _ = named.training_loss(sample)
    assert torch.equal(default, explicit)


def test_layer_and_head_are_checked() -> None:
    assert spec("fastwam_wan22", {**PIXEL, "layer": 17}).check() == []
    assert spec("fastwam_wan22", {**PIXEL, "head": "tokenwise"}).check() == []
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "layer": -1}))
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "layer": 30}))  # Wan2.2 has layers 0 to 29
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "layer": "last"}))
    assert "signal" in codes(spec("fastwam_wan22", {**PIXEL, "head": "mlp"}))
    try:
        model({**PIXEL, "layer": 17})  # the small test tower has two layers
    except SpecError as error:
        assert "layer 17 is outside video" in str(error)
    else:
        raise AssertionError("a layer the built tower does not have must be refused")


def test_the_tokenwise_head_predicts_at_every_token() -> None:
    from openxam.signals.predictors import TokenPredictor

    torch.manual_seed(0)
    head = TokenPredictor(12, 7, num_frames=2, dim=16, depth=2, heads=2).eval()
    tokens = torch.randn(2, 5, 12)
    assert head(tokens).shape == (2, 10, 7)  # frame by frame, each with one prediction per token
    assert TokenPredictor(12, 7, num_frames=1, depth=1, heads=2)(tokens).shape == (2, 5, 7)  # no projection
    # A padded token is not read: changing it leaves the predictions at the real tokens as they were.
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1, 4] = False
    changed = tokens.clone()
    changed[1, 4] = torch.randn(12)
    real = mask.repeat(1, 2)
    assert torch.allclose(head(tokens, mask)[real], head(changed, mask)[real], atol=1e-6)
    assert not torch.allclose(head(tokens)[real], head(changed)[real], atol=1e-6)


def test_the_tokenwise_head_in_a_model() -> None:
    sample = tiny.batch()
    probe = model(PIXEL, name="action_only_wan22")
    probe.train()
    count = _signal_inputs(probe, sample)[0].shape[1]  # tokens of the current frame
    grid = round(count**0.5)
    assert grid * grid == count
    tokenwise = {**PIXEL, "grid": grid, "head": "tokenwise", "layer": 0}
    net = tiny.built(ModelSpec.from_dict(_signal_alone(tokenwise)))
    assert _layers_trained(net, sample) == [True, False]
    assert all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in net.signals["pixel_obs"].predictor.out.parameters())
    wrong = model({**PIXEL, "grid": grid + 1, "head": "tokenwise"}, name="action_only_wan22")
    wrong.train()
    try:
        wrong.training_loss(sample)
    except ValueError as error:
        assert "head: tokenwise" in str(error)
    else:
        raise AssertionError("a target on another grid must be refused")


def test_padded_tokens_are_left_out_of_a_tokenwise_loss() -> None:
    from openxam.core.spec import LossSpec

    torch.manual_seed(0)
    signal = FutureSignal(LossSpec.parse({**PIXEL, "head": "tokenwise", "predictor": {"depth": 1, "heads": 2}}), 12).eval()
    video = torch.rand(2, 3, 5, 8, 8) * 2 - 1
    tokens = torch.randn(2, 4, 12)
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[0, 3] = False
    changed = tokens.clone()
    changed[0, 3] = torch.randn(12)
    assert torch.allclose(signal(tokens, video, None, mask), signal(changed, video, None, mask), atol=1e-6)
    assert not torch.allclose(signal(tokens, video), signal(changed, video), atol=1e-6)


def test_the_three_wan_configs_differ_in_one_place_each() -> None:
    fastwam, alone, jam = config("fastwam_wan22"), config("action_only_wan22"), config("jam_wan22")
    assert all(alone[key] == fastwam[key] for key in ("towers", "streams", "reads"))
    assert alone["losses"] == [loss for loss in fastwam["losses"] if loss["stream"] != "future"]
    assert {key: value for key, value in jam.items() if key != "losses"} == {
        key: value for key, value in alone.items() if key != "losses"
    }
    assert jam["losses"][:-1] == alone["losses"] and jam["losses"][-1]["type"] == "feature"
    assert jam["losses"][-1] == config("fastwam_future_wan22")["losses"][-1]


if __name__ == "__main__":
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            check()
            print(f"ok  {name}")
