from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multicamera4rc.datasets import partial_dense
from multicamera4rc.datasets.bridge import prepare_clip
from multicamera4rc.datasets.mixture import collate_adapter_samples


def test_world_pair_delta_is_rotated_into_reference_camera_gauge(monkeypatch):
    height, width = 28, 28
    K = np.array([[50.0, 0.0, 14.0], [0.0, 50.0, 14.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    theta = np.pi / 2.0
    reference_extrinsic = np.eye(4, dtype=np.float32)
    reference_extrinsic[:3, :3] = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0],
         [np.sin(theta), np.cos(theta), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    # Point at raw world [1, 0, 5] projects to (u=14, v=24) in reference camera [0, 1, 5].
    # Moving by raw world delta [1, 0, 0] to [2, 0, 5] must land at canonical [0, 2, 5]
    # with canonical displacement [0, 1, 0].
    raw_world_delta = np.zeros((height, width, 3), dtype=np.float32)
    raw_world_delta[..., 0] = 1.0
    pair_valid = np.ones((height, width), dtype=bool)

    monkeypatch.setattr(
        partial_dense,
        "replica_pairs",
        lambda clip: [[(1, raw_world_delta, pair_valid), None], [None, None]],
    )

    image = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 5.0, dtype=np.float32)
    clip = SimpleNamespace(
        images=[image, image],
        depths=[depth, depth],
        intrinsics=np.stack([K, K]),
        extrinsics=np.stack([reference_extrinsic, reference_extrinsic]),
        metadata={"extrinsics_convention": "w2c", "frame_indices": [0, 1]},
    )
    sample = prepare_clip(clip, image_size=(height, width), num_queries=0, image_mode="native")
    partial_dense.attach_partial_dense_recipe(
        clip,
        sample,
        kind="replica_flow",
        image_mode="native",
    )

    expected_delta = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32).expand(height, width, 3)
    assert torch.allclose(sample["targets"]["dense_pair_delta"][0, 0], expected_delta, atol=1e-6)

    batch = {
        "images": sample["images"][None],
        "camera_id": sample["camera_id"][None],
        "time_idx": sample["time_idx"][None],
        "observation_valid": sample["observation_valid"][None],
        "query_time_idx": sample["query_time_idx"][None],
        "targets": {k: v[None] for k, v in sample["targets"].items()},
    }
    materialized = partial_dense.materialize_partial_dense_targets(
        batch, torch.tensor([[0]]), normalize_scene=False
    )
    assert torch.allclose(
        materialized["trajectory"][0, 0, 0, 24, 14],
        torch.tensor([0.0, 1.0, 5.0]),
        atol=1e-5,
    )
    assert torch.allclose(
        materialized["trajectory"][0, 0, 1, 24, 14],
        torch.tensor([0.0, 2.0, 5.0]),
        atol=1e-5,
    )


@pytest.mark.parametrize("label", ["missing", "masked", "valid"])
def test_right_replica_routes_only_usable_pairs_to_motion(monkeypatch, label):
    side = 28
    image = np.zeros((side, side, 3), dtype=np.uint8)
    depth = np.ones((side, side), dtype=np.float32)
    k = np.array([[50., 0., 14.], [0., 50., 14.], [0., 0., 1.]], dtype=np.float32)
    # Use a labeled, static point to distinguish validity from motion magnitude.
    mask = np.zeros_like(depth, dtype=bool)
    mask[7, 9] = label != "missing"
    if label == "masked":
        depth[7, 9] = 0.
    vec = np.zeros((side, side, 3), dtype=np.float32)
    monkeypatch.setattr(partial_dense, "replica_pairs",
                        lambda clip: [[(1, vec, mask), None], [None, None]])
    clip = SimpleNamespace(
        images=[image, image], depths=[depth, depth],
        intrinsics=np.stack([k, k]), extrinsics=np.stack([np.eye(4), np.eye(4)]),
        metadata={"camera_name": "right", "frame_indices": [0, 1]},
    )
    sample = prepare_clip(clip, num_queries=0, image_mode="native")
    partial_dense.attach_partial_dense_recipe(clip, sample, kind="replica_flow", image_mode="native")
    batch = collate_adapter_samples([sample])
    motion = label == "valid"
    assert batch["effective_supervision"] == ["replica_flow" if motion else "geometry"]
    target = partial_dense.materialize_partial_dense_targets(batch, torch.tensor([[0]]))
    assert target["depth_valid"].any() and target["ray_valid"].any()
    assert target["trajectory_valid"][0, 0, 0].any()
    assert bool(target["displacement_valid"][0, 0, 1, 7, 9]) == motion
    assert not target["displacement"].any()
    if not motion:
        assert not target["displacement_valid"].any()
        assert not target["trajectory_valid"][0, 0, 1].any()
        assert (batch["targets"]["dense_pair_time"] == -1).all()

