"""Confidence-independent point-gradient supervision at calibrated GT pixels."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


POINT_GRADIENT_METRICS = (
    'point_gradient', 'point_gradient_pairs', 'point_gradient_observations',
)


@dataclass(frozen=True)
class PointGradientOptions:
    weight: float = 0.
    scales: tuple[int, ...] = (1, 2, 4)
    edge_threshold: float = .03
    minimum_valid_fraction: float = .01
    sample_stride: int = 2
    relative_floor_fraction: float = .01

    def __post_init__(self):
        if isinstance(self.weight, bool) or not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('point-gradient weight must be finite and nonnegative')
        if (not self.scales or any(isinstance(v, bool) or not isinstance(v, int) or v < 1
                                   for v in self.scales) or len(set(self.scales)) != len(self.scales)):
            raise ValueError('point-gradient scales must contain distinct positive integer strides')
        object.__setattr__(self, 'scales', tuple(self.scales))
        if isinstance(self.sample_stride, bool) or not isinstance(self.sample_stride, int) or self.sample_stride < 1:
            raise ValueError('point-gradient sample_stride must be a positive integer')
        for name in ('edge_threshold', 'minimum_valid_fraction', 'relative_floor_fraction'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} must be finite and in (0,1]')

    def to_config(self):
        return dict(weight=self.weight, scales=list(self.scales), edge_threshold=self.edge_threshold,
                    minimum_valid_fraction=self.minimum_valid_fraction, sample_stride=self.sample_stride,
                    relative_floor_fraction=self.relative_floor_fraction)


def _endpoints(stride, axis, step=1):
    if axis == -1:
        return (..., slice(None, None, step), slice(None, -stride, step)), (..., slice(None, None, step), slice(stride, None, step))
    return (..., slice(None, -stride, step), slice(None, None, step)), (..., slice(stride, None, step), slice(None, None, step))


def _whole_path(smooth, stride, axis):
    """Every unit edge must pass even when the two endpoint depths are equal."""
    if stride == 1:
        return smooth
    kernel = (1, stride) if axis == -1 else (stride, 1)
    blocked = F.max_pool2d((~smooth).flatten(0, 1)[:, None].float(), kernel, stride=1)
    return ~blocked[:, 0].unflatten(0, smooth.shape[:2]).bool()


def point_gradient_loss(prediction, truth, valid, K, options):
    """Compare spatial camera-frame XYZ differences, normalized with GT depth.

    Uses the GT pinhole rays for both XYZ differences, isolating the added
    gradient to depth (and any trainable shared depth features). Normalization
    uses mean GT endpoint depth with a per-image GT-derived floor. Only
    sufficiently dense GT maps and pairs connected by continuous GT depth are
    used. No data-dependent prediction mask, confidence or scale fit is used.
    """
    if prediction.shape != truth.shape or truth.shape != valid.shape or truth.ndim != 4:
        raise ValueError('point-gradient supervision requires matching [B,S,H,W] tensors')
    if K.shape != truth.shape[:2] + (3, 3):
        raise ValueError('point-gradient GT K must have shape [B,S,3,3]')
    prediction = prediction.float()
    zero = prediction[..., :0].sum()
    if not options.weight:
        return {}, zero
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        truth = truth.detach().to(prediction)
        K = K.detach().to(prediction)
        valid = valid.to(device=prediction.device, dtype=torch.bool)
        valid = valid & torch.isfinite(truth) & (truth > 0)
        camera_valid = torch.isfinite(K).all((-1, -2)) & (K[..., 0, 0] > 0) & (K[..., 1, 1] > 0)
        dense_valid = valid.float().mean((-1, -2)) >= options.minimum_valid_fraction
        valid = valid & (camera_valid & dense_valid)[..., None, None]
        if not valid.any():
            return {}, zero
        if not torch.isfinite(prediction[valid]).all() or (prediction[valid] <= 0).any():
            raise FloatingPointError('point-gradient depth prediction must be finite and positive on valid GT')
        h, w = truth.shape[-2:]
        gt = torch.where(valid, truth, 1.)
        depth_error = torch.where(valid, prediction, 0.) - torch.where(valid, truth, 0.)
        mean_depth = torch.where(valid, gt, 0.).sum((-1, -2)) / valid.sum((-1, -2)).clamp_min(1)
        tiny = torch.finfo(prediction.dtype).tiny
        floor = (options.relative_floor_fraction * mean_depth)[..., None, None]
        K = torch.where(camera_valid[..., None, None], K, torch.eye(3, device=K.device, dtype=K.dtype))
        x = torch.arange(w, device=prediction.device, dtype=prediction.dtype)
        y = torch.arange(h, device=prediction.device, dtype=prediction.dtype)
        rx = ((x - K[..., 0, 2, None]) / K[..., 0, 0, None])[..., None, :]
        ry = ((y - K[..., 1, 2, None]) / K[..., 1, 1, None])[..., :, None]
        xyz_errors = depth_error * rx, depth_error * ry, depth_error
        fits, counts = [], []
        for axis in (-1, -2):
            left, right = _endpoints(1, axis)
            near = torch.minimum(gt[left], gt[right])
            smooth = valid[left] & valid[right] & ((gt[right] - gt[left]).abs() <= options.edge_threshold * near)
            for stride in options.scales:
                if truth.shape[axis] <= stride:
                    continue
                step = options.sample_stride
                kept = _whole_path(smooth, stride, axis)[..., ::step, ::step]
                count = kept.sum((-1, -2))
                supported = count > 0
                if not supported.any():
                    continue
                left, right = _endpoints(stride, axis, step)
                denominator = torch.maximum(.5 * (gt[left] + gt[right]), floor).clamp_min(tiny)
                residual = torch.stack(tuple((e[right] - e[left]) / denominator for e in xyz_errors), -1)
                if not torch.isfinite(residual[kept]).all():
                    raise FloatingPointError('nonfinite normalized point-gradient residual')
                norm = torch.where(kept[..., None], residual, 0.).norm(dim=-1)
                observation_mean = norm.sum((-1, -2)) / count.clamp_min(1)
                clip_mean = observation_mean.sum(1) / supported.sum(1).clamp_min(1)
                fits.append(clip_mean[supported.any(1)].mean())
                counts.append(count)
        if not fits:
            return {}, zero
        fit = torch.stack(fits).mean()
        counts = torch.stack(counts).sum(0)
    return dict(point_gradient=fit, point_gradient_pairs=counts.sum().float(),
                point_gradient_observations=(counts > 0).sum().float()), options.weight * fit
