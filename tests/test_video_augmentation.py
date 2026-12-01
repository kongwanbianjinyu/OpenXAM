"""The optional train-time augmentation of camera clips."""

import pytest
import torch
from omegaconf import OmegaConf

from openxam.data.lerobot.transforms.image import VideoAugmentation

RECIPE = OmegaConf.to_container(OmegaConf.load("configs/data/augmentation/jam_libero.yaml"))
RECIPE.pop("_target_")


def clips(frames=3, cameras=2):
    return [torch.rand(1, 3, 32, 32).repeat(frames, 1, 1, 1) for _ in range(cameras)]


def test_probability_zero_changes_nothing():
    torch.manual_seed(0)
    before = clips()
    after = VideoAugmentation(**{**RECIPE, "p": 0.0})(before)
    assert all(torch.equal(a, b) for a, b in zip(after, before))


def test_recipe_keeps_shape_and_range_and_changes_pixels():
    torch.manual_seed(0)
    before = clips()
    after = VideoAugmentation(**{**RECIPE, "p": 1.0})(before)
    for a, b in zip(after, before):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
        assert not torch.allclose(a, b)


def test_all_frames_of_a_camera_share_parameters_and_cameras_do_not():
    torch.manual_seed(0)
    same = torch.rand(1, 3, 32, 32).repeat(4, 1, 1, 1)
    first, second = VideoAugmentation(**{**RECIPE, "p": 1.0})([same, same.clone()])
    assert torch.allclose(first, first[:1].expand_as(first))      # identical frames stay identical
    assert not torch.allclose(first, second)                      # the two cameras drew separately


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        VideoAugmentation(augment_types=["blur"])
    with pytest.raises(ValueError):
        VideoAugmentation()([torch.zeros(3, 32, 32)])
