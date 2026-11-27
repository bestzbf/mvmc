"""Comprehensive unit tests for Tier 1 (checkpoint-compatible) and Tier 2
(zero-initialized residual) upgrades motivated by Tier 0 diagnostics.
"""

from __future__ import annotations

import math

import pytest
import torch

from multicamera4rc import MultiCamera4RC, MultiCamera4RCConfig
from multicamera4rc.checkpoint import load_native_partial_weights
from multicamera4rc.distributed import DistributedContext, aggregate_metrics
from multicamera4rc.edges import compute_depth_normal_edge, gt_depth_edge_band, sample_edge_4corner
from multicamera4rc.geometry import unproject_depth
from multicamera4rc.losses import MultiCamera4RCLoss


def _make_synthetic_batch(b=1, views=2, times=2, h=42, w=70, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = views * times
    images = torch.rand(b, s, 3, h, w, generator=g)
    cam_list, time_list = [], []
    for c in range(views):
        for t in range(times):
            cam_list.append(c)
            time_list.append(t)
    camera_id = torch.tensor([cam_list] * b, dtype=torch.long)
    time_idx = torch.tensor([time_list] * b, dtype=torch.long)
    obs_valid = torch.ones(b, s, dtype=torch.bool)
    query_times = torch.arange(times, dtype=torch.long)[None].expand(b, -1)
    src_list = [0] if views == 1 else [0, times]
    source_obs = torch.tensor([src_list] * b, dtype=torch.long)

    # Smooth scene with a crisp foreground box (depth step 1.2 m vs 3.5 m).
    depth = torch.full((b, s, h, w), 3.5, dtype=torch.float32)
    depth[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.2
    depth_valid = torch.ones(b, s, h, w, dtype=torch.bool)

    K = torch.zeros(b, s, 3, 3, dtype=torch.float32)
    K[..., 0, 0] = float(w)
    K[..., 1, 1] = float(w)
    K[..., 0, 2] = (w - 1) / 2.0
    K[..., 1, 2] = (h - 1) / 2.0
    K[..., 2, 2] = 1.0

    c2w = torch.eye(4, dtype=torch.float32)[None, None].expand(b, s, 4, 4).clone()
    for idx in range(s):
        c = cam_list[idx]
        t = time_list[idx]
        c2w[:, idx, 0, 3] = 0.25 * c + 0.05 * t
        c2w[:, idx, 1, 3] = -0.04 * c

    base = unproject_depth(depth, K, c2w)
    q = source_obs.shape[1]
    traj = torch.zeros(b, q, times, h, w, 3, dtype=torch.float32)
    disp = torch.zeros_like(traj)
    fg = torch.zeros(b, q, times, h, w, dtype=torch.bool)
    for qi in range(q):
        src_bp = base[:, source_obs[0, qi]]  # [B, H, W, 3]
        src_t = time_list[int(source_obs[0, qi])]
        for ti in range(times):
            dt = float(ti - src_t)
            shift = torch.zeros_like(src_bp)
            shift[:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 0] = 0.08 * dt
            disp[:, qi, ti] = shift
            traj[:, qi, ti] = src_bp + shift
            fg[:, qi, ti, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True

    vis = torch.ones(b, q, times, views, h, w, dtype=torch.float32)
    vis_valid = torch.ones_like(vis, dtype=torch.bool)

    targets = dict(
        depth=depth,
        depth_valid=depth_valid,
        K=K,
        c2w=c2w,
        camera_valid=torch.ones(b, s, dtype=torch.bool),
        camera_translation_valid=torch.ones(b, s, dtype=torch.bool),
        trajectory=traj,
        trajectory_valid=torch.ones(b, q, times, h, w, dtype=torch.bool),
        displacement=disp,
        displacement_valid=torch.ones(b, q, times, h, w, dtype=torch.bool),
        trajectory_foreground=fg,
        visibility=vis,
        visibility_valid=vis_valid,
        scene_scale=torch.ones(b, dtype=torch.float32),
    )
    return images, camera_id, time_idx, obs_valid, query_times, source_obs, targets


def test_edges_depth_normal_edge_and_4corner_sampling():
    _, _, _, _, _, _, targets = _make_synthetic_batch(b=1, views=1, times=1, h=28, w=28)
    depth = targets["depth"]
    K = targets["K"]
    c2w = targets["c2w"]
    bp = unproject_depth(depth, K, c2w)

    edge_mask, jump = compute_depth_normal_edge(bp, c2w, depth)
    assert edge_mask.shape == (1, 1, 28, 28)
    assert edge_mask.dtype == torch.bool
    assert jump.shape == (1, 1, 28, 28)
    assert torch.isfinite(jump).all()
    # Flat interior of foreground box (around center 14, 14) must not be an edge.
    assert not edge_mask[0, 0, 14, 14].item()
    # Boundary between foreground (1.2 m) and background (3.5 m) must be flagged.
    assert edge_mask[0, 0, 7, 14].item() or edge_mask[0, 0, 6, 14].item()
    assert jump[0, 0, 7, 14].item() > 0.5

    # Test 4-corner sampling hits when querying midpoint between edge and non-edge pixel.
    grid = torch.zeros(1, 2, 1, 2)
    # Center of box (14, 14) -> off edge
    grid[0, 0, 0, 0] = 2.0 * (14.0 + 0.5) / 28.0 - 1.0
    grid[0, 0, 0, 1] = 2.0 * (14.0 + 0.5) / 28.0 - 1.0
    # Boundary (14, 6.5) -> on edge
    grid[0, 1, 0, 0] = 2.0 * (14.0 + 0.5) / 28.0 - 1.0
    grid[0, 1, 0, 1] = 2.0 * (6.5 + 0.5) / 28.0 - 1.0
    any_hit, prob = sample_edge_4corner(edge_mask[0], grid)
    assert not any_hit[0, 0].item() and prob[0, 0].item() == pytest.approx(0.0)
    assert any_hit[0, 1].item() and prob[0, 1].item() > 0.0

    band = gt_depth_edge_band(depth, targets["depth_valid"], rel_threshold=0.03, dilation_radius=2)
    assert band[0, 0, 7, 14].item()
    assert not band[0, 0, 0, 0].item()


def test_tier1a_edge_masked_depth_gradient_cross_camera_rel_point_and_edge_band():
    images, cam_id, time_idx, obs_valid, q_times, src_obs, targets = _make_synthetic_batch(
        b=1, views=2, times=2, h=28, w=28
    )
    # Default legacy to_config must omit all newly introduced disabled keys.
    legacy = MultiCamera4RCLoss()
    legacy_cfg = legacy.to_config()
    for forbidden in (
        "patch_matching_options", "depth_gradient_edge_threshold",
        "depth_edge_band_weight", "depth_refiner_coarse_weight",
        "refinement_iteration_weight", "coarse_trajectory_weight",
    ):
        assert forbidden not in legacy_cfg

    # Build a synthetic prediction matching GT on flat regions but shifted slightly at the box boundary.
    pred_depth = targets["depth"].clone().requires_grad_(True)
    pred_K = targets["K"].clone().requires_grad_(True)
    pred_c2w = targets["c2w"].clone().requires_grad_(True)
    pred = dict(
        depth=pred_depth,
        K=pred_K,
        c2w=pred_c2w,
        trajectory=targets["trajectory"].clone().requires_grad_(True),
        displacement=targets["displacement"].clone().requires_grad_(True),
        camera_id=cam_id,
        time_idx=time_idx,
        observation_valid=obs_valid,
        source_obs_idx=src_obs,
        source_valid=torch.ones_like(src_obs, dtype=torch.bool),
        source_time_idx=torch.gather(time_idx, 1, src_obs),
        query_time_idx=q_times,
        output_camera_id=torch.tensor([[0, 1]]),
        output_camera_valid=torch.tensor([[True, True]]),
    )
    crit = MultiCamera4RCLoss(
        weights={"depth": 0.0, "camera": 0.0, "ray": 0.0, "trajectory": 0.0,
                 "displacement": 0.0, "visibility": 0.0, "static": 0.0,
                 "depth_gradient": 1.0, "velocity": 0.0},
        depth_gradient_confidence=False,
        depth_gradient_edge_threshold=0.03,
        depth_edge_band_weight=0.5,
        joint_geometry_options={
            "cross_camera_relative_point_weight": 0.25,
            "cross_camera_relative_point_max_pixels": 512,
        },
    )
    # Exact GT -> zero loss on all three new terms.
    out_zero = crit(pred, targets)
    assert out_zero["depth_gradient"].item() == pytest.approx(0.0, abs=1e-6)
    assert out_zero["depth_edge_band"].item() == pytest.approx(0.0, abs=1e-6)
    assert out_zero["joint_cross_camera_relative_point_epe"].item() == pytest.approx(0.0, abs=1e-5)
    assert out_zero["joint_cross_camera_relative_point_pairs"].item() > 0

    # Perturb predictions -> verify finite non-zero gradients to depth, K, and c2w.
    pred_depth2 = (targets["depth"] * 1.05).detach().requires_grad_(True)
    pred_K2 = (targets["K"] * torch.tensor([[1.02, 1.0, 1.0], [1.0, 1.02, 1.0], [1.0, 1.0, 1.0]])).detach().requires_grad_(True)
    pred_c2w2 = targets["c2w"].clone()
    pred_c2w2[..., :3, 3] += 0.02
    pred_c2w2 = pred_c2w2.detach().requires_grad_(True)
    pred2 = dict(pred, depth=pred_depth2, K=pred_K2, c2w=pred_c2w2)
    out = crit(pred2, targets)
    out["loss"].backward()
    for t in (pred_depth2, pred_K2, pred_c2w2):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum().item() > 0


def test_tier1b_v1_iterations_patch_matching_and_skip_encode_grad_equivalence():
    torch.manual_seed(7)
    cfg = MultiCamera4RCConfig.tiny(
        refinement_dim=16, refinement_heads=4, refinement_iterations=3,
        refinement_radius=1, refinement_levels=2, refinement_max_update=0.15,
        decoder_memory="all_observations", gradient_checkpointing=False,
    )
    model = MultiCamera4RC(cfg).train()
    # Freeze geometry/backbone (Tier 1B motion-only stage).
    for mod in (model.backbone, model.head, model.cam_dec):
        mod.requires_grad_(False)
        mod.eval()
    assert model.can_skip_encode_grad()
    model.trajectory_refiner.return_matching_evidence = True
    model.trajectory_refiner.return_iterations = True
    model.return_coarse_trajectory = True

    images, cam_id, time_idx, obs_valid, q_times, src_obs, targets = _make_synthetic_batch(
        b=1, views=2, times=2, h=28, w=28, seed=1
    )
    crit = MultiCamera4RCLoss(
        weights={"depth": 0.0, "camera": 0.0, "ray": 0.0, "trajectory": 1.0,
                 "displacement": 1.0, "visibility": 0.1, "static": 0.0,
                 "depth_gradient": 0.0, "velocity": 0.5},
        unweighted_regression_weight=1.0,
        foreground_fraction=0.5,
        refinement_iteration_weight=0.5,
        coarse_trajectory_weight=0.3,
        patch_matching_options={"weight": 0.05, "temperature": 0.1, "max_pairs": 128, "max_center_error_px": 20.0},
    )

    # Path A: normal forward
    pred_a = model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=True)
    assert "coarse_trajectory" in pred_a
    assert pred_a["refinement_iterations"].shape == (1, 2, 2, 2, 28, 28, 3)
    assert "matching_logits" in pred_a
    loss_a = crit(pred_a, targets)["loss"]
    loss_a.backward()
    grads_a = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    # Path B: encode wrapped in torch.no_grad() (as in train.py --motion-only)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        scene = model.encode(images, cam_id, time_idx, obs_valid)
    pred_b = model.decode(scene, q_times, src_obs, return_visibility=True)
    loss_b = crit(pred_b, targets)["loss"]
    loss_b.backward()
    grads_b = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    assert abs(loss_a.item() - loss_b.item()) < 1e-6
    for name in grads_a:
        assert torch.allclose(grads_a[name], grads_b[name], atol=1e-5, rtol=1e-4), f"grad mismatch on {name}"
    assert any(grads_a[n].abs().sum() > 0 for n in grads_a if n.startswith("trajectory_refiner."))
    assert any(grads_a[n].abs().sum() > 0 for n in grads_a if n.startswith("motion_decoder."))


def test_tier2_1_refiner_v2_zero_init_nondivisible_hw_chunking_and_grads():
    torch.manual_seed(11)
    # Non-divisible by 4 resolution (42x70 -> mirrors 546x966 where H%4==2, W%4==2).
    cfg = MultiCamera4RCConfig.tiny(
        refinement_dim=16, refinement_heads=4, refinement_iterations=3,
        refinement_radius=2, refinement_levels=2, refinement_max_update=0.15,
        refinement_version="v2", refinement_stride=4, refinement_chunk_size=17,
        decoder_memory="all_observations", gradient_checkpointing=False,
    )
    assert cfg.to_dict()["refinement_version"] == "v2"
    model = MultiCamera4RC(cfg).eval()
    model.return_coarse_trajectory = True

    images, cam_id, time_idx, obs_valid, q_times, src_obs, targets = _make_synthetic_batch(
        b=1, views=2, times=2, h=42, w=70, seed=3
    )
    with torch.no_grad():
        out_chunked = model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=False)
        # Step-0 zero-init residual must produce EXACT zero correction vs coarse trajectory!
        diff0 = (out_chunked["trajectory"] - out_chunked["coarse_trajectory"]).abs().max().item()
        assert diff0 == 0.0

        # Non-zero parameters check chunk invariance: perturb delta_head + surf_pull_gain.
        model.trajectory_refiner.delta_head.weight.fill_(0.05)
        model.trajectory_refiner.surf_pull_gain.fill_(0.3)
        out_c17 = model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=False)
        model.trajectory_refiner.chunk_size = 4096
        out_full = model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=False)
        assert torch.allclose(out_c17["trajectory"], out_full["trajectory"], atol=1e-5)
        # Source anchor frame displacement must remain strictly zero.
        assert out_c17["displacement"][0, 0, 0].abs().max().item() == pytest.approx(0.0, abs=1e-6)
        assert out_c17["displacement"][0, 1, 0].abs().max().item() == pytest.approx(0.0, abs=1e-6)

    # Verify full gradient flow through RGBEncoder, surface pull, edge penalty, iterations & patch matching.
    model = MultiCamera4RC(cfg).train()
    for mod in (model.backbone, model.head, model.cam_dec):
        mod.requires_grad_(False)
        mod.eval()
    model.trajectory_refiner.return_matching_evidence = True
    model.trajectory_refiner.return_iterations = True
    model.return_coarse_trajectory = True

    crit = MultiCamera4RCLoss(
        weights={"depth": 0.0, "camera": 0.0, "ray": 0.0, "trajectory": 1.0,
                 "displacement": 1.0, "visibility": 0.0, "static": 0.0,
                 "depth_gradient": 0.0, "velocity": 0.0},
        unweighted_regression_weight=1.0,
        refinement_iteration_weight=0.5,
        coarse_trajectory_weight=0.2,
        patch_matching_options={"weight": 0.05, "temperature": 0.1, "max_pairs": 256, "max_center_error_px": 25.0},
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        pred = model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=False)
        terms = crit(pred, targets)
        terms["loss"].backward()
        opt.step()

    ref_params = dict(model.trajectory_refiner.named_parameters())
    for key in ("surf_pull_gain", "delta_head.weight", "rgb_fuse_proj.weight",
                "view_encoder.0.weight", "edge_penalty", "surf_gate.weight"):
        g = ref_params[key].grad
        assert g is not None and torch.isfinite(g).all(), f"bad grad on {key}"
    assert ref_params["surf_pull_gain"].grad.abs().item() > 0
    assert ref_params["delta_head.weight"].grad.abs().sum().item() > 0
    assert ref_params["rgb_fuse_proj.weight"].grad.abs().sum().item() > 0


def test_tier2_2_bilateral_depth_refiner_zero_init_eq10_and_grads():
    torch.manual_seed(19)
    cfg = MultiCamera4RCConfig.tiny(
        depth_refiner="bilateral", depth_refiner_dim=16, depth_refiner_iterations=2,
        gradient_checkpointing=False,
    )
    model = MultiCamera4RC(cfg).train()
    images, cam_id, time_idx, obs_valid, q_times, src_obs, targets = _make_synthetic_batch(
        b=1, views=2, times=1, h=42, w=70, seed=5
    )
    scene = model.encode(images, cam_id, time_idx, obs_valid)
    assert "coarse_depth" in scene.geometry
    assert (scene.geometry["depth"] > 0).all()
    assert torch.isfinite(scene.geometry["depth"]).all()
    # Zero-initialized bilateral refiner must equal coarse DualDPT depth bit-identically at step 0.
    assert (scene.geometry["depth"] - scene.geometry["coarse_depth"]).abs().max().item() == 0.0

    # Verify Eq. 10 coarse_depth_loss activates when depth weight > 0 and skips when depth weight == 0.
    pred = model.decode(scene, q_times, src_obs, return_visibility=False)
    crit_geom = MultiCamera4RCLoss(
        weights={"depth": 1.0, "camera": 0.0, "ray": 0.0, "trajectory": 0.0,
                 "displacement": 0.0, "visibility": 0.0, "static": 0.0,
                 "depth_gradient": 0.0, "velocity": 0.0},
        depth_edge_band_weight=0.5,
        point_gradient_options={"weight": 0.25},
        depth_refiner_coarse_weight=0.5,
    )
    terms_geom = crit_geom(pred, targets)
    assert "coarse_depth_loss" in terms_geom
    assert "depth_edge_band" in terms_geom

    # Two steps verify gradients reach bilateral steps (including depth_sigma and edge_penalty).
    opt = torch.optim.AdamW(model.depth_refiner.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        sc = model.encode(images, cam_id, time_idx, obs_valid)
        pr = model.decode(sc, q_times, src_obs, return_visibility=False)
        crit_geom(pr, targets)["loss"].backward()
        opt.step()
    dr_params = dict(model.depth_refiner.named_parameters())
    assert dr_params["steps.0.delta_head.weight"].grad.abs().sum().item() > 0
    assert dr_params["steps.0.depth_sigma"].grad.abs().item() > 0

    crit_motion = MultiCamera4RCLoss(
        weights={"depth": 0.0, "camera": 0.0, "ray": 0.0, "trajectory": 1.0,
                 "displacement": 0.0, "visibility": 0.0, "static": 0.0,
                 "depth_gradient": 0.0, "velocity": 0.0},
    )
    terms_motion = crit_motion(pred, targets)
    assert "coarse_depth_loss" not in terms_motion


def test_tier2_3_partial_native_upgrade_spatial_adaln_and_edge_visibility():
    torch.manual_seed(23)
    base_cfg = MultiCamera4RCConfig.tiny(
        refinement_dim=16, refinement_heads=4, refinement_iterations=2,
        refinement_radius=1, refinement_levels=2, gradient_checkpointing=False,
    )
    base_model = MultiCamera4RC(base_cfg).eval()
    ckpt = dict(architecture="multicamera4rc", config=base_cfg.to_dict(), model=base_model.state_dict(), step=230000)

    # Upgrade to spatial_adaln + edge_aware visibility + bilateral depth_refiner (same v1 refiner -> identical step-0 output!).
    up_cfg = MultiCamera4RCConfig.tiny(
        refinement_dim=16, refinement_heads=4, refinement_iterations=2,
        refinement_radius=1, refinement_levels=2,
        depth_refiner="bilateral", depth_refiner_dim=16, depth_refiner_iterations=2,
        motion_spatial_adaln=True, visibility_edge_aware=True,
        gradient_checkpointing=False,
    )
    up_model = MultiCamera4RC(up_cfg).eval()
    report = load_native_partial_weights(up_model, ckpt)
    assert report["matched"] == len(base_model.state_dict())
    assert any(k.startswith("depth_refiner.") for k in report["newly_initialized"])
    assert any(k.startswith("motion_decoder.spatial_geom_encoder.") for k in report["newly_initialized"])
    assert any(k.startswith("visibility_head.edge_cue_proj.") for k in report["newly_initialized"])

    images, cam_id, time_idx, obs_valid, q_times, src_obs, targets = _make_synthetic_batch(
        b=1, views=2, times=2, h=28, w=28, seed=9
    )
    with torch.no_grad():
        out_base = base_model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=True)
        out_up = up_model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=True)
    assert torch.allclose(out_base["depth"], out_up["depth"], atol=1e-6)
    assert torch.allclose(out_base["trajectory"], out_up["trajectory"], atol=1e-5)
    assert torch.allclose(out_base["visibility_logits"], out_up["visibility_logits"], atol=1e-5)

    # Also test upgrading a trained v1 checkpoint (nonzero delta_head) into v2 refiner.
    with torch.no_grad():
        base_model.trajectory_refiner.delta_head.weight.fill_(0.05)
        base_model.trajectory_refiner.delta_head.bias.fill_(0.01)
    trained_ckpt = dict(
        architecture="multicamera4rc", config=base_cfg.to_dict(), model=base_model.state_dict(), step=230000
    )
    v2_cfg = MultiCamera4RCConfig.tiny(
        refinement_dim=16, refinement_heads=4, refinement_iterations=2,
        refinement_radius=2, refinement_levels=2, refinement_version="v2",
        motion_spatial_adaln=True, visibility_edge_aware=True, gradient_checkpointing=False,
    )
    v2_model = MultiCamera4RC(v2_cfg).train()
    v2_report = load_native_partial_weights(v2_model, trained_ckpt)
    assert v2_report["matched"] > 0
    assert all(k.startswith("trajectory_refiner.") for k in v2_report["replaced_upgrade_keys"])
    assert v2_model.trajectory_refiner.delta_head.weight.abs().max().item() == 0.0
    v2_model.return_coarse_trajectory = True
    with torch.no_grad():
        out_v2_step0 = v2_model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=False)
        assert (out_v2_step0["trajectory"] - out_v2_step0["coarse_trajectory"]).abs().max().item() == 0.0

    # Verify gradients reach spatial_geom_encoder and edge_cue_proj.
    out_v2 = v2_model(images, cam_id, time_idx, q_times, src_obs, obs_valid, return_visibility=True)
    crit = MultiCamera4RCLoss(weights={"depth": 0.0, "camera": 0.0, "ray": 0.0, "trajectory": 1.0,
                                       "displacement": 0.0, "visibility": 0.5, "static": 0.0,
                                       "depth_gradient": 0.0, "velocity": 0.0})
    crit(out_v2, targets)["loss"].backward()
    assert v2_model.motion_decoder.spatial_geom_encoder[-1].weight.grad.abs().sum().item() > 0
    assert v2_model.visibility_head.edge_cue_proj.weight.grad.abs().sum().item() > 0


def test_distributed_metrics_registry_accepts_all_tier1_tier2_metrics():
    ctx = DistributedContext(device=torch.device("cpu"))
    sample = {
        "loss": torch.tensor(1.0),
        "depth_edge_band": torch.tensor(0.1),
        "depth_edge_band_pixels": torch.tensor(50.0),
        "coarse_depth_loss": torch.tensor(0.2),
        "coarse_trajectory_loss": torch.tensor(0.3),
        "refinement_iteration_loss": torch.tensor(0.15),
        "patch_matching_loss": torch.tensor(0.8),
        "patch_matching_pairs": torch.tensor(64.0),
        "patch_matching_center_error_px": torch.tensor(3.5),
        "joint_cross_camera_relative_point_epe": torch.tensor(0.04),
        "joint_cross_camera_relative_point_pairs": torch.tensor(4.0),
        "joint_cross_camera_relative_point_pixels": torch.tensor(512.0),
    }
    agg = aggregate_metrics(ctx, sample)
    assert set(agg) == set(sample)
    assert all(math.isfinite(v) for v in agg.values())


def test_optimizer_step_skips_no_grad_loss():
    from multicamera4rc.train import _optimizer_step

    model = torch.nn.Linear(4, 2)
    before = model.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    # Leaf scalar without grad_fn (e.g. motion-only on a geometry-only batch).
    norm, skipped = _optimizer_step(torch.zeros(()), model, opt, scaler, 1.0)
    assert skipped is True
    assert float(norm) == 0.0
    assert torch.equal(model.weight, before)

    # Gradient accumulation end with zero microbatches having grad_fn.
    norm2, skipped2 = _optimizer_step(None, model, opt, scaler, 1.0)
    assert skipped2 is True
    assert float(norm2) == 0.0
    assert torch.equal(model.weight, before)

    # Normal loss with requires_grad=True still updates weights.
    x = torch.randn(3, 4)
    loss = model(x).pow(2).mean()
    norm3, skipped3 = _optimizer_step(loss, model, opt, scaler, 1.0)
    assert skipped3 is False
    assert float(norm3) > 0.0
    assert not torch.equal(model.weight, before)
