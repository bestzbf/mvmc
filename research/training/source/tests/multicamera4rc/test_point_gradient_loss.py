import pytest
import torch

from multicamera4rc.losses import MultiCamera4RCLoss
from multicamera4rc.point_gradient import PointGradientOptions, point_gradient_loss


def camera(batch=1, observations=1, h=12, w=14):
    K = torch.eye(3).expand(batch, observations, 3, 3).clone()
    K[..., 0, 0] = 9.
    K[..., 1, 1] = 10.
    K[..., 0, 2] = (w - 1) / 2
    K[..., 1, 2] = (h - 1) / 2
    return K


def run(pred, truth, valid, K, **kwargs):
    options = PointGradientOptions(weight=1., **kwargs)
    return point_gradient_loss(pred, truth, valid, K, options)


def test_exact_gt_has_zero_pgm_and_disabled_default_is_not_serialized():
    truth = torch.full((1, 1, 12, 14), 2.)
    valid = torch.ones_like(truth, dtype=torch.bool)
    terms, loss = run(truth.clone(), truth, valid, camera())
    assert terms["point_gradient"].item() == pytest.approx(0., abs=1e-7)
    assert loss.item() == pytest.approx(0., abs=1e-7)
    assert "point_gradient_options" not in MultiCamera4RCLoss().to_config()


def test_pgm_provides_depth_gradient_and_round_trips_opt_in_config():
    truth = torch.full((1, 1, 12, 14), 2.)
    prediction = truth.clone()
    prediction[..., 6:, 7:] += .4
    prediction.requires_grad_()
    valid = torch.ones_like(truth, dtype=torch.bool)
    terms, loss = run(prediction, truth, valid, camera())
    loss.backward()
    assert terms["point_gradient"].item() > 0
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() > 0

    criterion = MultiCamera4RCLoss(point_gradient_options={"weight": .05})
    config = criterion.to_config()
    assert config["point_gradient_options"]["weight"] == .05
    assert MultiCamera4RCLoss(**config).to_config() == config


def test_criterion_can_train_depth_from_pgm_alone_without_confidence_weighting():
    truth = torch.full((1, 1, 12, 14), 2.)
    prediction = (truth + .1).requires_grad_()
    K = camera()
    c2w = torch.eye(4).reshape(1, 1, 4, 4)
    criterion = MultiCamera4RCLoss(
        depth_weight=0., camera_weight=0., ray_weight=0., trajectory_weight=0.,
        displacement_weight=0., visibility_weight=0., static_weight=0., velocity_weight=0.,
        point_gradient_options={"weight": .05},
    )
    result = criterion(
        {"depth": prediction, "K": K, "c2w": c2w,
         "observation_valid": torch.ones(1, 1, dtype=torch.bool)},
        {"depth": truth, "depth_valid": torch.ones_like(truth, dtype=torch.bool),
         "K": K, "c2w": c2w, "camera_valid": torch.ones(1, 1, dtype=torch.bool)},
    )
    result["loss"].backward()
    assert result["point_gradient"].item() > 0
    assert prediction.grad is not None and prediction.grad.abs().sum() > 0


def test_gt_discontinuities_and_invalid_neighbours_are_excluded():
    truth = torch.full((1, 1, 12, 14), 2.)
    truth[..., 7:] = 4.
    prediction = truth.clone().requires_grad_()
    valid = torch.ones_like(truth, dtype=torch.bool)
    baseline, _ = run(prediction, truth, valid, camera(), scales=(1,))
    # The depth edge removes all horizontal pairs that cross it, while vertical
    # pairs within each surface remain available.
    assert baseline["point_gradient_pairs"].item() < (12 * 13 + 11 * 14)
    assert baseline["point_gradient_pairs"].item() == 78
    valid[..., 2:5, 2:6] = False
    masked, _ = run(prediction, truth, valid, camera(), scales=(1,))
    assert masked["point_gradient_pairs"].item() < baseline["point_gradient_pairs"].item()


def test_multiscale_pair_is_removed_when_any_intermediate_gt_edge_is_crossed():
    truth = torch.full((1, 1, 4, 8), 2.)
    truth[..., 3] = 4.
    prediction = truth.clone()
    valid = torch.ones_like(truth, dtype=torch.bool)
    terms, _ = run(prediction, truth, valid, camera(h=4, w=8),
                   scales=(2,), sample_stride=1)
    # Across width, only starts 0, 4 and 5 survive. Start x=2 has equal
    # endpoint depths (x=2 and x=4), but crosses the two-pixel foreground
    # spike and must still be rejected.
    assert terms["point_gradient_pairs"].item() == 4 * 3 + 2 * 8


def test_sparse_maps_below_density_gate_do_not_contribute():
    truth = torch.full((1, 1, 12, 14), 2.)
    prediction = (truth + .2).requires_grad_()
    valid = torch.zeros_like(truth, dtype=torch.bool)
    valid[..., 3, 3] = True
    terms, loss = run(prediction, truth, valid, camera(), minimum_valid_fraction=.01)
    assert terms == {}
    assert loss.item() == 0.
