"""Local patch/pixel-matching supervision for TrajectoryRefiner (v1 and v2).

The refiner builds a local source/target feature correlation volume at its
finest pyramid grid (H/14 for v1, H/4 for v2).  This module turns GT 2D
projections of source grid centers into a bounded cross-entropy target for
that correlation volume.  Only GT geometry/cameras construct labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F


PATCH_MATCHING_METRICS = (
    "patch_matching_loss",
    "patch_matching_pairs",
    "patch_matching_center_error_px",
)


@dataclass(frozen=True)
class PatchMatchingOptions:
    weight: float = 0.0
    temperature: float = 0.1
    max_pairs: int = 2048
    max_center_error_px: float = 10.5

    def __post_init__(self):
        if isinstance(self.weight, bool) or not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("patch matching weight must be finite and nonnegative")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("patch matching temperature must be finite and positive")
        if isinstance(self.max_pairs, bool) or not isinstance(self.max_pairs, int) or self.max_pairs <= 0:
            raise ValueError("patch matching max_pairs must be a positive integer")
        if not math.isfinite(self.max_center_error_px) or self.max_center_error_px <= 0:
            raise ValueError("patch matching max_center_error_px must be finite and positive")

    def to_config(self) -> dict:
        return dict(
            weight=self.weight,
            temperature=self.temperature,
            max_pairs=self.max_pairs,
            max_center_error_px=self.max_center_error_px,
        )


def _resize_vector(value: Tensor, size: tuple[int, int]) -> Tensor:
    if value.shape[-3:-1] == size:
        return value
    leading, channels = value.shape[:-3], value.shape[-1]
    image = value.reshape(-1, *value.shape[-3:]).permute(0, 3, 1, 2)
    resized = F.interpolate(image.float(), size=size, mode="bilinear", align_corners=False)
    return resized.permute(0, 2, 3, 1).reshape(*leading, *size, channels).to(value.dtype)


def _resize_mask(value: Tensor, size: tuple[int, int]) -> Tensor:
    if value.shape[-2:] == size:
        return value.bool()
    image = value.reshape(-1, 1, *value.shape[-2:]).float()
    resized = F.interpolate(image, size=size, mode="nearest")
    return resized.reshape(*value.shape[:-2], *size).bool()


def _project(points: Tensor, K: Tensor, c2w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
    z = camera[..., 2]
    projected = camera @ K.transpose(0, 1)
    uv = projected[..., :2] / z[..., None].clamp_min(1e-6)
    finite = torch.isfinite(camera).all(-1) & torch.isfinite(uv).all(-1)
    return uv, z, finite


def patch_matching_losses(pred, target, options: PatchMatchingOptions):
    zero = pred["trajectory"].new_zeros((), dtype=torch.float32)
    metrics = {"patch_matching_pairs": zero}
    if not options.weight:
        return metrics, zero
    required = {
        "matching_logits", "matching_center_uv", "matching_support",
        "matching_offsets_uv", "source_obs_idx", "source_valid",
        "query_time_idx", "camera_id", "time_idx", "observation_valid",
        "output_camera_id", "output_camera_valid",
    }
    if "matching_logits" not in pred:
        return metrics, zero
    if required - set(pred) or not {"trajectory", "trajectory_valid", "K", "c2w"} <= set(target):
        raise ValueError("patch matching needs raw local correlations, metadata, and GT trajectory/cameras")

    logits = pred["matching_logits"].float()
    centres = pred["matching_center_uv"].float()
    support = pred["matching_support"].bool()
    offsets = pred["matching_offsets_uv"].to(logits.device).float()
    if logits.ndim != 6 or centres.shape != logits.shape[:-1] + (2,) or support.shape != logits.shape:
        raise ValueError("matching tensors must be [B,Q,T,C,N,K] with matching centres [..,2]")
    if offsets.shape != (logits.shape[-1], 2):
        raise ValueError("matching_offsets_uv does not match the local correlation window")

    batch, queries, times, cameras, patches, _ = logits.shape
    truth = target["trajectory"].to(logits.device)
    valid_truth = target["trajectory_valid"].to(logits.device).bool()
    if truth.ndim != 6 or truth.shape[:3] != (batch, queries, times) or truth.shape[-1] != 3:
        raise ValueError("trajectory GT must be [B,Q,T,H,W,3] and match prediction slots")

    pred_h, pred_w = pred["trajectory"].shape[-3:-1]
    gt_h, gt_w = truth.shape[-3:-1]
    patch_grid = pred.get("matching_patch_grid")
    if patch_grid is None:
        patch_h = int(round(patches ** 0.5))
        while patch_h > 1 and patches % patch_h:
            patch_h -= 1
        if patch_h <= 0 or patches % patch_h:
            raise ValueError("cannot infer patch grid from matching logits")
        patch_w = patches // patch_h
    else:
        patch_h, patch_w = int(patch_grid[0]), int(patch_grid[1])
        if patch_h * patch_w != patches:
            raise ValueError("matching_patch_grid does not match logits patch count")

    # Rescale matching centres/offsets into GT pixel coordinates if canvases differ.
    sx, sy = gt_w / pred_w, gt_h / pred_h
    if (gt_h, gt_w) != (pred_h, pred_w):
        scale_xy = centres.new_tensor((sx, sy))
        centres = (centres + 0.5) * scale_xy - 0.5
        offsets = offsets * scale_xy

    # Sample GT trajectory on the exact pixel-center grid corresponding to matching patches.
    stride_hw = pred.get("matching_grid_stride")
    if stride_hw is not None:
        st_y, st_x = float(stride_hw[0]) * sy, float(stride_hw[1]) * sx
        ys = ((torch.arange(patch_h, device=logits.device, dtype=torch.float32) + 0.5) * st_y - 0.5).clamp(0, gt_h - 1)
        xs = ((torch.arange(patch_w, device=logits.device, dtype=torch.float32) + 0.5) * st_x - 0.5).clamp(0, gt_w - 1)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        sample_grid = torch.stack((2.0 * (gx + 0.5) / gt_w - 1.0, 2.0 * (gy + 0.5) / gt_h - 1.0), dim=-1)
        grid_bqt = sample_grid[None].expand(batch * queries * times, -1, -1, -1)
        truth_grid = F.grid_sample(
            truth.float().reshape(batch * queries * times, gt_h, gt_w, 3).permute(0, 3, 1, 2),
            grid_bqt, mode="bilinear", align_corners=False, padding_mode="border",
        ).permute(0, 2, 3, 1).reshape(batch, queries, times, patches, 3)
        valid_grid = F.grid_sample(
            valid_truth.float().reshape(batch * queries * times, 1, gt_h, gt_w),
            grid_bqt, mode="nearest", align_corners=False, padding_mode="border",
        ).reshape(batch, queries, times, patches) > 0.5
    else:
        truth_grid = _resize_vector(truth, (patch_h, patch_w)).reshape(batch, queries, times, patches, 3)
        valid_grid = _resize_mask(valid_truth, (patch_h, patch_w)).reshape(batch, queries, times, patches)

    gt_visibility = target.get("visibility")
    gt_visibility_valid = target.get("visibility_valid")
    if gt_visibility is not None:
        gt_visibility = gt_visibility.to(logits.device)
    if gt_visibility_valid is not None:
        gt_visibility_valid = gt_visibility_valid.to(logits.device)

    observed = pred["observation_valid"].bool()
    camera_known = observed & target.get("camera_valid", observed).to(logits.device).bool()
    camera_known = camera_known & target.get("camera_translation_valid", observed).to(logits.device).bool()

    losses, errors = [], []
    with torch.autocast(device_type=logits.device.type, enabled=False):
        for bi in range(batch):
            for qi in range(queries):
                if not pred["source_valid"][bi, qi]:
                    continue
                src_obs = int(pred["source_obs_idx"][bi, qi].item())
                for ti in range(times):
                    t_val = pred["query_time_idx"][bi, ti]
                    points = truth_grid[bi, qi, ti].float()
                    point_valid = valid_grid[bi, qi, ti] & torch.isfinite(points).all(-1)
                    if not point_valid.any():
                        continue
                    for ci in range(cameras):
                        if not pred["output_camera_valid"][bi, ci]:
                            continue
                        cam_val = pred["output_camera_id"][bi, ci]
                        slots = (
                            camera_known[bi]
                            & (pred["time_idx"][bi] == t_val)
                            & (pred["camera_id"][bi] == cam_val)
                        ).nonzero().flatten()
                        if len(slots) != 1:
                            continue
                        si = int(slots[0].item())
                        if si == src_obs:
                            continue
                        K = target["K"][bi, si].to(logits.device).float()
                        c2w = target["c2w"][bi, si].to(logits.device).float()
                        if not (torch.isfinite(K).all() and torch.isfinite(c2w).all()):
                            continue
                        uv, z, finite = _project(points, K, c2w)
                        good = point_valid & finite & (z > 1e-6)
                        good &= (uv[:, 0] >= 0) & (uv[:, 0] <= gt_w - 1)
                        good &= (uv[:, 1] >= 0) & (uv[:, 1] <= gt_h - 1)
                        if gt_visibility is not None and gt_visibility_valid is not None:
                            if gt_visibility.ndim == 6 and gt_visibility.shape[3] > ci:
                                vis = _resize_mask(gt_visibility[bi, qi, ti, ci].bool(), (patch_h, patch_w)).reshape(patches)
                                vis_known = _resize_mask(gt_visibility_valid[bi, qi, ti, ci].bool(), (patch_h, patch_w)).reshape(patches)
                                good &= (~vis_known) | vis
                        if not good.any():
                            continue
                        delta = uv - centres[bi, qi, ti, ci]
                        distance = ((delta[:, None] - offsets[None]) ** 2).sum(-1).sqrt()
                        nearest, labels = distance.min(-1)
                        good &= nearest <= options.max_center_error_px
                        good &= support[bi, qi, ti, ci, torch.arange(patches, device=logits.device), labels]
                        if not good.any():
                            continue
                        ids = good.nonzero().flatten()
                        row_support = support[bi, qi, ti, ci, ids]
                        row_logits = (logits[bi, qi, ti, ci, ids] / options.temperature).masked_fill(~row_support, -1e4)
                        losses.append(F.cross_entropy(row_logits, labels[ids], reduction="none"))
                        errors.append(nearest[ids])

    if not losses:
        return metrics, zero
    values = torch.cat(losses)
    error_values = torch.cat(errors)
    if values.numel() > options.max_pairs:
        keep = torch.linspace(0, values.numel() - 1, options.max_pairs, device=values.device).long()
        values = values[keep]
        error_values = error_values[keep]
    loss = values.mean()
    metrics["patch_matching_loss"] = loss
    metrics["patch_matching_pairs"] = zero.new_tensor(values.numel())
    metrics["patch_matching_center_error_px"] = error_values.mean().detach()
    return metrics, options.weight * loss
