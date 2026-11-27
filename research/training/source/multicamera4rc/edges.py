"""Pure-PyTorch depth-normal discontinuity detection and 4-corner edge sampling.

Exact vectorized port of Pi4's ``depth_normal_edge`` (3x3 relative depth jump
and 3x3 dilated surface-normal discontinuity) plus continuous depth-jump ratios
and strict 4-corner bilinear edge sampling used by Tier 1/Tier 2 modules.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def compute_depth_normal_edge(
    base_points: Tensor,
    c2w: Tensor,
    depth: Tensor,
    *,
    depth_rel_thresh: float = 0.03,
    normal_deg: float = 5.0,
) -> tuple[Tensor, Tensor]:
    """Compute per-pixel depth+normal edge masks and relative 3x3 depth jumps.

    Args:
        base_points: World 3D points ``[..., H, W, 3]``.
        c2w: Camera-to-world transforms ``[..., 4, 4]`` matching leading axes.
        depth: Camera-frame depth ``[..., H, W]``.
        depth_rel_thresh: Minimum 3x3 ``(max - min) / depth`` jump ratio.
        normal_deg: Minimum 3x3 neighbor normal angle (degrees) before dilation.

    Returns:
        ``(edge_mask, depth_jump_ratio)`` both shaped ``[..., H, W]``, where
        ``edge_mask`` is ``bool`` and ``depth_jump_ratio`` is finite ``float32``.
    """
    if base_points.ndim < 3 or base_points.shape[-1] != 3:
        raise ValueError("base_points must have shape [..., H, W, 3]")
    leading = base_points.shape[:-3]
    h, w = base_points.shape[-3:-1]
    if depth.shape != (*leading, h, w) or c2w.shape != (*leading, 4, 4):
        raise ValueError("depth/c2w shapes must match base_points leading and spatial axes")

    with torch.no_grad():
        with torch.autocast(device_type=base_points.device.type, enabled=False):
            bp = base_points.detach().float().reshape(-1, h, w, 3)
            pose = c2w.detach().float().reshape(-1, 4, 4)
            z_in = depth.detach().float().reshape(-1, h, w)
            n = bp.shape[0]
            if n == 0:
                empty_b = torch.zeros((*leading, h, w), dtype=torch.bool, device=base_points.device)
                empty_f = torch.zeros((*leading, h, w), dtype=torch.float32, device=base_points.device)
                return empty_b, empty_f

            rel = bp - pose[:, None, None, :3, 3]
            cam = torch.einsum("nhwj,njk->nhwk", rel, pose[:, :3, :3])
            valid = torch.isfinite(z_in) & (z_in > 1e-6) & torch.isfinite(cam).all(dim=-1) & (cam[..., 2] > 0)

            cam_z = cam[..., 2].unsqueeze(1)
            valid_4d = valid.unsqueeze(1)
            neg_inf = torch.tensor(-torch.inf, device=cam.device, dtype=cam.dtype)
            maximum = F.max_pool2d(torch.where(valid_4d, cam_z, neg_inf), 3, 1, 1)
            minimum = -F.max_pool2d(torch.where(valid_4d, -cam_z, neg_inf), 3, 1, 1)
            jump_ratio = ((maximum - minimum) / cam_z.clamp_min(1e-8)).nan_to_num(nan=0.0, posinf=10.0, neginf=0.0)[:, 0]
            jump_ratio = torch.where(valid, jump_ratio, torch.zeros_like(jump_ratio))
            depth_edges = jump_ratio > depth_rel_thresh

            safe_pts = torch.where(valid[..., None], cam, torch.zeros_like(cam))
            padded = F.pad(safe_pts.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
            vpad = F.pad(valid, (1, 1, 1, 1))
            nbrs = (
                padded[:, :-2, 1:-1],
                padded[:, 1:-1, :-2],
                padded[:, 2:, 1:-1],
                padded[:, 1:-1, 2:],
            )
            vnbrs = (
                vpad[:, :-2, 1:-1],
                vpad[:, 1:-1, :-2],
                vpad[:, 2:, 1:-1],
                vpad[:, 1:-1, 2:],
            )
            normals = torch.zeros_like(cam)
            nvalid = torch.zeros_like(valid)
            for idx in range(4):
                nxt = (idx + 1) % 4
                keep = valid & vnbrs[idx] & vnbrs[nxt]
                cross = torch.linalg.cross(nbrs[idx] - cam, nbrs[nxt] - cam, dim=-1)
                normals = normals + torch.where(keep[..., None], F.normalize(cross, dim=-1, eps=1e-12), 0.0)
                nvalid = nvalid | keep
            normals = F.normalize(normals, dim=-1, eps=1e-12).nan_to_num(0.0)

            pnorm = F.pad(normals.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
            pvnorm = F.pad(nvalid.unsqueeze(1).float(), (1, 1, 1, 1), mode="replicate")[:, 0].bool()
            nedges = torch.zeros_like(valid)
            cos_thr = math.cos(math.radians(normal_deg))
            for dy in range(3):
                for dx in range(3):
                    nb = pnorm[:, dy:dy + h, dx:dx + w]
                    kb = pvnorm[:, dy:dy + h, dx:dx + w]
                    dot = (normals * nb).sum(dim=-1).clamp(-1.0, 1.0)
                    nedges = nedges | (kb & (dot < cos_thr))
            nedges = F.max_pool2d(nedges.unsqueeze(1).float(), 3, 1, 1)[:, 0].bool()
            edges = depth_edges & nedges & nvalid & valid
            return edges.reshape(*leading, h, w), jump_ratio.clamp(0.0, 10.0).reshape(*leading, h, w)


def sample_edge_4corner(edge_mask: Tensor, grid: Tensor) -> tuple[Tensor, Tensor]:
    """Sample a ``[M, H, W]`` edge mask at ``align_corners=False`` normalized coordinates.

    Args:
        edge_mask: Boolean or float tensor ``[M, H, W]``.
        grid: Normalized grid ``[M, N, 1, 2]`` in ``[-1, 1]``.

    Returns:
        ``(any_hit, edge_prob)`` shaped ``[M, N]`` where ``any_hit`` is ``bool``
        (true if any active bilinear corner with weight > 1e-6 is an edge) and
        ``edge_prob`` is the bilinear edge fraction in ``[0, 1]``.
    """
    if edge_mask.ndim != 3 or grid.ndim != 4 or grid.shape[0] != edge_mask.shape[0] or grid.shape[-2:] != (1, 2):
        raise ValueError("sample_edge_4corner expects edge_mask [M,H,W] and grid [M,N,1,2]")
    m, h, w = edge_mask.shape
    mask_b = edge_mask.bool()
    g = grid[:, :, 0, :].float()
    u = ((g[..., 0] + 1.0) * 0.5 * w - 0.5).clamp(0.0, max(0.0, w - 1.0))
    v = ((g[..., 1] + 1.0) * 0.5 * h - 0.5).clamp(0.0, max(0.0, h - 1.0))
    x0 = torch.floor(u).long()
    y0 = torch.floor(v).long()
    wx = u - x0.float()
    wy = v - y0.float()
    batch_ids = torch.arange(m, device=edge_mask.device)[:, None]
    any_hit = torch.zeros((m, g.shape[1]), dtype=torch.bool, device=edge_mask.device)
    edge_prob = torch.zeros((m, g.shape[1]), dtype=torch.float32, device=edge_mask.device)
    for dx, dy, cw in (
        (0, 0, (1.0 - wx) * (1.0 - wy)),
        (1, 0, wx * (1.0 - wy)),
        (0, 1, (1.0 - wx) * wy),
        (1, 1, wx * wy),
    ):
        cx = (x0 + dx).clamp(0, w - 1)
        cy = (y0 + dy).clamp(0, h - 1)
        corner = mask_b[batch_ids, cy, cx]
        any_hit = any_hit | ((cw > 1e-6) & corner)
        edge_prob = edge_prob + cw * corner.float()
    return any_hit, edge_prob


def gt_depth_edge_band(
    depth: Tensor,
    valid: Tensor,
    *,
    rel_threshold: float = 0.03,
    dilation_radius: int = 3,
) -> Tensor:
    """Return a boolean band around GT depth discontinuities for edge-focused depth supervision."""
    if depth.ndim < 2 or depth.shape != valid.shape:
        raise ValueError("gt_depth_edge_band expects matching [..., H, W] depth and valid tensors")
    leading = depth.shape[:-2]
    h, w = depth.shape[-2:]
    with torch.no_grad():
        d = depth.detach().float().reshape(-1, 1, h, w)
        v = (valid.bool() & torch.isfinite(depth) & (depth > 0)).reshape(-1, 1, h, w)
        neg_inf = torch.tensor(-torch.inf, device=d.device, dtype=d.dtype)
        dmax = F.max_pool2d(torch.where(v, d, neg_inf), 3, 1, 1)
        dmin = -F.max_pool2d(torch.where(v, -d, neg_inf), 3, 1, 1)
        jump = ((dmax - dmin) / dmin.clamp_min(1e-6)).nan_to_num(0.0)
        raw_edge = v & (jump > rel_threshold)
        k = 2 * dilation_radius + 1
        band = F.max_pool2d(raw_edge.float(), k, 1, dilation_radius).bool() & v
        return band[:, 0].reshape(*leading, h, w)
