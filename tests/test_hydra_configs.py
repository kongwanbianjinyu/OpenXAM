"""The Hydra config of the new model must compose, and match the old one where they overlap.

Needs Hydra, but not PyTorch weights, a GPU or data:

    python tests/test_hydra_configs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openxam.utils.config_resolvers import register_default_resolvers  # noqa: E402

register_default_resolvers()


def composed(task: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        # The default output directory holds the time of day, which would make two configs
        # composed a second apart differ.
        config = compose("train", overrides=[f"task={task}", "output_dir=./runs/test"])
    return OmegaConf.to_container(config, resolve=True)


# old model name, new spec, model_variant
TASKS = {
    "fastwam": ("mot", "fastwam_wan22", "mot"),
    "mot_joint": ("mot_joint", "mot_joint_wan22", "mot_joint"),
    "mot_idm": ("mot_idm", "mot_idm_wan22", "mot_idm"),
    "unified": ("unified", "unified_wan22", "unified"),
    "hidden": ("hidden", "hidden_wan22", "hidden"),
}
SHARED = (
    "backbone",
    "action_dim",
    "state_dim",
    "projector_hidden_dim",
    "action_dit_pretrained_path",
    "skip_dit_load_from_pretrain",
    "action_dit_config",
    "video_scheduler",
    "action_scheduler",
)


def spec(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / "xam" / f"{name}.yaml").read_text())


def test_tasks_without_a_future_differ_from_fastwam_in_the_spec_and_the_evaluation() -> None:
    """Evaluation during training generates the future video, which these models do not do."""
    names = sorted(path.stem[len("libero_xam_"):-len("_wan22")] for path in (ROOT / "configs" / "task").glob("libero_xam_signal_*_wan22.yaml"))
    for name in ("action_only", "jam", *names):
        base = composed("libero_xam_fastwam_wan22")
        task = composed(f"libero_xam_{name}_wan22")
        assert (base["model"].pop("spec"), task["model"].pop("spec")) == ("fastwam_wan22", f"{name}_wan22")
        assert (base.pop("eval_every"), task.pop("eval_every")) == (1000, 0)
        assert base == task, name


def test_each_new_task_differs_from_the_old_one_only_in_the_model_entry() -> None:
    for new_name, (old_name, spec_name, variant) in TASKS.items():
        old = composed(f"libero_easywam_{old_name}_wan22")
        new = composed(f"libero_xam_{new_name}_wan22")
        for section in ("data", "batch_size", "learning_rate", "max_steps", "weight_decay"):
            assert old[section] == new[section], (new_name, section)
        old_model, new_model = old["model"], new["model"]
        assert new_model["_target_"] == "openxam.runtime.create_xam"
        assert (new_model["spec"], new_model["model_variant"]) == (spec_name, variant), new_name
        for key in SHARED:
            if key == "action_dim" and key not in new_model and "action_dit_config" in new_model:
                assert old_model.get(key, new_model["action_dit_config"][key]) == new_model["action_dit_config"][key]
            elif key in old_model or key in new_model:
                assert old_model.get(key) == new_model.get(key), (new_name, key)
        assert old_model["state_position"] == "sequence", new_name
        assert old_model["loss"] == {"lambda_video": 1.0, "lambda_action": 1.0}, new_name


def test_settings_that_moved_into_the_spec_agree() -> None:
    hidden = composed("libero_easywam_hidden_wan22")["model"]
    read = spec("hidden_wan22")["towers"]["action"]["context"][0]
    assert read["layer"] == hidden["video_hidden_layer"] and read["grad"] is not hidden["detach_video_hidden"]
    idm = composed("libero_easywam_mot_idm_wan22")["model"]
    assert spec("mot_idm_wan22")["train"][0]["sometimes_noisy"]["future_c"] == idm["video_cond_noise_prob"]



def test_language_model_tasks_compose_without_a_text_encoder() -> None:
    """A language tower reads the instruction itself, in the shape the spec knows for it."""
    sys.path.insert(0, str(ROOT / "src"))
    from openxam.core.spec import KNOWN_SHAPES

    signals = sorted(
        path.stem[len("libero_xam_"):-len("_qwen3vl")]
        for path in (ROOT / "configs" / "task").glob("libero_xam_signal_*_qwen3vl.yaml")
    )
    for name in ("vla", "jam", "action_only", "vla_layer", *signals):
        config = composed(f"libero_xam_{name}_qwen3vl")
        model, data = config["model"], config["data"]["train"]
        assert model["spec"] == f"{name}_qwen3vl" and model["_target_"] == "openxam.runtime.create_xam"
        shape = KNOWN_SHAPES[spec(model["spec"])["towers"]["vlm"]["kind"]]
        assert (model["backbone"]["num_layers"], model["backbone"]["num_heads"]) == (shape.layers, shape.heads)
        assert data["text_embedding_cache_dir"] is None and data["text_encoder_id"] is None
        assert config["eval_every"] == 0
        assert model["action_dit_config"]["action_dim"] == 7 and model["state_dim"] == 8


if __name__ == "__main__":
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            check()
            print(f"ok  {name}")
