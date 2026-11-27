import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multicamera4rc.joint_geometry import (  # noqa: E402
    JointGeometryOptions,
    _temporal_pairs,
    joint_geometry_losses,
)


def _pose(x):
    value = torch.eye(4).repeat(1, len(x), 1, 1)
    value[0, :, 0, 3] = torch.as_tensor(x)
    return value


def _metadata(cameras, times):
    count = len(cameras)
    return {
        "camera_id": torch.tensor([cameras]),
        "time_idx": torch.tensor([times]),
        "observation_valid": torch.ones(1, count, dtype=torch.bool),
    }


def test_temporal_pairs_are_same_camera_and_stratified_with_cap():
    times = list(range(0, 25, 2)) + [0]
    metadata = _metadata([0] * 13 + [1], times)
    b, bins, i, j = _temporal_pairs(
        metadata["observation_valid"], metadata["camera_id"],
        metadata["time_idx"], max_pairs_per_bin=2,
    )
    assert b.numel() > 0
    assert all(int(v) <= 2 for v in torch.bincount(b * 3 + bins).tolist())
    assert torch.all(metadata["camera_id"][b, i] == metadata["camera_id"][b, j])
    assert torch.all(metadata["time_idx"][b, i] < metadata["time_idx"][b, j])
    assert set(bins.tolist()) == {0, 1, 2}
    assert not any(key.startswith("temporal_") for key in JointGeometryOptions().to_config())


def test_temporal_relative_pose_is_opt_in_and_translation_validity_is_authoritative():
    gt = _pose([0., 1., 2., 20.])
    prediction = dict(_metadata([0, 0, 0, 0], [0, 1, 2, 20]), c2w=_pose([0., 1.2, 2., 21.]))
    target = dict(_metadata([0, 0, 0, 0], [0, 1, 2, 20]), c2w=gt,
                  camera_valid=torch.ones(1, 4, dtype=torch.bool),
                  camera_translation_valid=torch.tensor([[True, False, True, True]]))

    control = JointGeometryOptions(diagnostics=False)
    terms, total = joint_geometry_losses(prediction, target, control)
    assert not any(key.startswith("joint_temporal_") for key in terms)
    assert total == 0

    candidate = JointGeometryOptions(
        diagnostics=False, temporal_rotation_weight=1.,
        temporal_translation_weight=1., temporal_max_pairs_per_bin=8,
    )
    terms, total = joint_geometry_losses(prediction, target, candidate)
    assert terms["joint_temporal_rotation_pairs"] > 0
    # The invalid t=1 translation cannot contribute, but valid pose rotations
    # and translations remain supervised.
    assert terms["joint_temporal_translation_pairs"] < terms["joint_temporal_rotation_pairs"]
    assert terms["joint_temporal_relative_translation_epe"] > 0
    assert total > 0
    pseudo = dict(target, sparse_trajectory_is_pseudo=torch.tensor([True]))
    terms, total = joint_geometry_losses(prediction, pseudo, candidate)
    assert not terms and total == 0


def test_same_time_cross_camera_relative_pose_remains_separate():
    gt = _pose([0., 0.])
    prediction = dict(_metadata([0, 1], [0, 0]), c2w=_pose([0., .1]))
    target = dict(_metadata([0, 1], [0, 0]), c2w=gt,
                  camera_valid=torch.ones(1, 2, dtype=torch.bool),
                  camera_translation_valid=torch.ones(1, 2, dtype=torch.bool))
    options = JointGeometryOptions(relative_pose_weight=1., diagnostics=False)
    terms, total = joint_geometry_losses(prediction, target, options)
    assert terms["joint_rotation_pairs"] == 1
    assert terms["joint_translation_pairs"] == 1
    assert "joint_temporal_rotation_pairs" not in terms
    assert total > 0


def test_temporal_relative_point_uses_source_depth_only_and_is_opt_in():
    b, s, h, w = 1, 3, 3, 4
    gt_depth = torch.full((b, s, h, w), 2.)
    pred_depth = gt_depth.clone()
    pred_depth[:, 0, 1, 2] += .2
    pred_depth.requires_grad_()
    K = torch.eye(3).reshape(1, 1, 3, 3).repeat(b, s, 1, 1)
    K[..., 0, 0] = K[..., 1, 1] = 20.
    K[..., 0, 2], K[..., 1, 2] = 1.5, 1.
    c2w = _pose([0., .1, .2])
    pred_K = K.clone().requires_grad_()
    pred_c2w = (c2w + torch.zeros_like(c2w)).requires_grad_()
    metadata = _metadata([0, 0, 0], [0, 1, 20])
    valid = torch.zeros_like(gt_depth, dtype=torch.bool)
    valid[:, 0] = True
    # Dense adapters use camera_valid unless they supply stricter separate
    # translation validity. Both destination depth maps are unknown.
    target = dict(metadata, depth=gt_depth, depth_valid=valid,
                  K=K, c2w=c2w, camera_valid=torch.ones(b, s, dtype=torch.bool))
    pred = dict(metadata, depth=pred_depth, K=pred_K, c2w=pred_c2w)

    control = JointGeometryOptions(diagnostics=False)
    terms, total = joint_geometry_losses(pred, target, control)
    assert not any(key.startswith("joint_temporal_relative_point") for key in terms)
    assert total == 0

    options = JointGeometryOptions(diagnostics=False, temporal_relative_point_weight=1.,
                                   temporal_max_pairs_per_bin=8,
                                   temporal_relative_point_max_pixels=8)
    terms, total = joint_geometry_losses(pred, target, options)
    assert terms["joint_temporal_relative_point_pairs"] == 2
    assert terms["joint_temporal_relative_point_pixels"] == 16
    assert total > 0
    total.backward()
    assert pred_depth.grad is not None and pred_depth.grad.abs().sum() > 0
    assert pred_depth.grad[:, 1:].abs().sum() == 0
    assert pred_K.grad is not None and pred_K.grad.abs().sum() > 0
    assert pred_c2w.grad is not None and pred_c2w.grad.abs().sum() > 0
