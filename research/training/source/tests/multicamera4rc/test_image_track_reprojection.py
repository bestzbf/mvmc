from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multicamera4rc.datasets.augmentation import crop_sample
from multicamera4rc.datasets.bridge import prepare_clip
from multicamera4rc.datasets.image_tracks import attach_image_tracks
from multicamera4rc.geometry import resize_intrinsics
from multicamera4rc.losses import MultiCamera4RCLoss
from multicamera4rc.reprojection import ReprojectionOptions, image_track_reprojection_losses


def test_fitted_full_white_input_stays_in_unit_rgb_range():
    clip = SimpleNamespace(images=[np.full((37, 63, 3), 255, dtype=np.uint8)], metadata={},
                           intrinsics=np.eye(3)[None], extrinsics=np.eye(4)[None])
    sample = prepare_clip(clip, image_mode='fit', image_size=(70, 84), num_queries=0)
    assert sample['images'].max() == 1
    assert sample['images'].min() >= 0


def test_direct_pixels_use_source_and_target_affines_and_mask_outside_roi():
    clip = SimpleNamespace(images=[np.zeros((56, 84, 3), np.uint8), np.zeros((42, 70, 3), np.uint8)],
                           metadata={})
    sample = dict(images=torch.zeros(2, 3, 56, 84), camera_id=torch.tensor([3, 6]),
                  targets=dict(K=torch.eye(3).repeat(2, 1, 1)))
    uv0 = np.array([[20., 22.], [20., 22.]])
    uv1 = np.array([[24., 25.], [50., 27.]])
    attach_image_tracks(clip, sample, [(0, 1, uv0, uv1)], 8, (56, 84), 'resize')
    expected = (torch.tensor(uv1, dtype=torch.float32) + .5) * torch.tensor([84 / 70, 56 / 42]) - .5
    torch.testing.assert_close(sample['targets']['image_track_uv'], expected)
    cropped = crop_sample(sample, [[4, 6, 42, 42], [6, 12, 42, 42]])['targets']
    torch.testing.assert_close(cropped['image_track_queries'][0], torch.tensor([0., 14., 18.]))
    torch.testing.assert_close(cropped['image_track_uv'], expected - torch.tensor([12, 6]))
    assert cropped['image_track_valid'].tolist() == [True, False]


def test_measured_endpoint_projection_is_exact_and_only_updates_displacement():
    h, w, th, tw = 7, 9, 11, 15
    trajectory = torch.zeros(1, 1, 2, h, w, 3)
    trajectory[..., 2] = 2
    trajectory.requires_grad_()
    camera = torch.eye(4).repeat(1, 2, 1, 1)
    camera[0, 1, 0, 3] = .3
    camera.requires_grad_()
    k = torch.tensor([[[[6., 0., 4.], [0., 7., 3.], [0., 0., 1.]],
                       [[9., 0., 4.5], [0., 8., 2.5], [0., 0., 1.]]]], requires_grad=True)
    displacement = torch.zeros_like(trajectory).detach()
    displacement[0, 0, 1, ..., 0] = .5
    exact = displacement.clone()
    displacement[0, 0, 1, ..., 0] = .2
    displacement.requires_grad_()
    truth = resize_intrinsics(k.detach(), (h, w), (th, tw))[0, 1] @ torch.tensor([.2, 0., 2.])
    gt_uv = (truth[:2] / truth[2]).reshape(1, 1, 2)
    pred = dict(trajectory=trajectory, displacement=displacement, K=k, c2w=camera,
                motion_confidence=torch.ones(1, 1, 2, h, w), source_obs_idx=torch.tensor([[0]]),
                source_valid=torch.tensor([[True]]), source_time_idx=torch.tensor([[5]]),
                query_time_idx=torch.tensor([[5, 9]]), time_idx=torch.tensor([[5, 9]]),
                observation_valid=torch.tensor([[True, True]]))
    target = dict(depth=torch.zeros(1, 2, th, tw), image_track_queries=torch.tensor([[[0., 7., 5.]]]),
                  image_track_obs=torch.tensor([[1]]), image_track_uv=gt_uv,
                  image_track_valid=torch.tensor([[True]]))
    options = ReprojectionOptions(weight=0, image_track_weight=.05)
    terms, loss = image_track_reprojection_losses(dict(pred, displacement=exact), target, options)
    assert terms['image_track_pixels'] == 1
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-7, rtol=0)
    _, perturbed = image_track_reprojection_losses(pred, target, options)
    assert perturbed > 0
    depth_grad, pose_grad, k_grad, motion_grad = torch.autograd.grad(
        perturbed, (trajectory, camera, k, displacement), allow_unused=True)
    assert depth_grad is pose_grad is k_grad is None
    assert motion_grad[0, 0, 1, ..., 0].sum() < 0
    assert not motion_grad[0, 0, 0].any()
    assert not image_track_reprojection_losses(pred, target, ReprojectionOptions())[0]


@pytest.mark.parametrize('include_source_time', [True, False])
def test_measured_endpoints_with_masked_padding(include_source_time):
    # The decoder internally evaluates the source frame but only returns the
    # requested target time. Its world trajectory is source anchor + motion.
    times = torch.tensor([[5, 9]] if include_source_time else [[9]])
    motion = torch.zeros(1, 1, times.shape[1], 3, 5, 3)
    motion[:, :, -1, ..., 0] = 0.25
    motion.requires_grad_()
    xyz = (motion.detach() + torch.tensor([0., 0., 2.])).requires_grad_()
    pred = dict(trajectory=xyz, displacement=motion,
                K=torch.eye(3).repeat(1, 2, 1, 1), c2w=torch.eye(4).repeat(1, 2, 1, 1),
                motion_confidence=torch.ones_like(motion[..., 0]), source_obs_idx=torch.tensor([[0]]),
                source_valid=torch.tensor([[True]]), source_time_idx=torch.tensor([[5]]),
                query_time_idx=times, time_idx=torch.tensor([[5, 9]]),
                observation_valid=torch.tensor([[True, True]]))
    target = dict(image_track_queries=torch.tensor([[[0., 2., 1.]]]), image_track_obs=torch.tensor([[1]]),
                  image_track_uv=torch.tensor([[[0.125, 0.]]]), image_track_valid=torch.tensor([[True]]))
    criterion = MultiCamera4RCLoss(reprojection_options=dict(weight=0., image_track_weight=1.))
    terms = criterion(pred, target)
    exact = terms['loss']
    assert terms['image_track_pixels'] == 1
    torch.testing.assert_close(exact, torch.zeros_like(exact))

    target['image_track_uv'][0, 0, 0] = 0.25
    expected = criterion(pred, target)['loss']
    padded = dict(image_track_queries=torch.tensor([[[0., 2., 1.], [float('nan')] * 3]]),
                  image_track_uv=torch.tensor([[[0.25, 0.], [float('nan')] * 2]]),
                  image_track_obs=torch.tensor([[1, -1]]), image_track_valid=torch.tensor([[True, False]]))
    terms = criterion(pred, padded)
    loss = terms['loss']
    assert terms['image_track_pixels'] == 1 and loss > 0
    torch.testing.assert_close(loss, expected)
    motion_grad, xyz_grad = torch.autograd.grad(loss, (motion, xyz), allow_unused=True)
    assert xyz_grad is None
    assert motion_grad[..., 0].sum() < 0
