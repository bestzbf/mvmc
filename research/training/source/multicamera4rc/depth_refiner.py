"""Tier 2.2: Pure-PyTorch edge-isolated bilateral depth refiner (zero external deps).

Tier 0 showed that off-edge ``base_points`` on DexYCB are already accurate
(0.0536 m EPE, 5.97% AbsRel), while ``depth_normal_edge`` pixels explode 5.9x
(0.3162 m EPE, 35.85% AbsRel) because DualDPT's 2D spatial convolutions blend
foreground and background across depth discontinuities.

This module refines ``log_depth`` on an H/2 lattice using 3 iterations of
depth-color bilateral 5x5 local neighborhood attention: affinity explicitly
penalizes depth jumps and edge neighbors so aggregation stays within the same
physical surface, followed by learned 2x edge-guided convex upsampling.
Its residual output layer is strictly zero-initialized so step-0 predictions
are bit-identical to the parent checkpoint's DualDPT depth.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_fn

from .edges import compute_depth_normal_edge
from .geometry import unproject_depth


class _BilateralStep(nn.Module):
    """5x5 local depth-color bilateral attention update on [N, D, H2, W2]."""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        self.dim = dim
        self.k = kernel_size
        self.pad = kernel_size // 2
        groups = 8 if dim % 8 == 0 else max(1, math.gcd(dim, 4))
        self.norm = nn.GroupNorm(groups, dim)
        self.q_proj = nn.Conv2d(dim, dim // 2, 1)
        self.k_proj = nn.Conv2d(dim, dim // 2, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.dz_embed = nn.Conv2d(2, dim, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GroupNorm(groups, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )
        self.delta_head = nn.Conv2d(dim, 1, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        self.depth_sigma = nn.Parameter(torch.tensor(8.0))
        self.edge_penalty = nn.Parameter(torch.tensor(2.0))

    def forward(self, hidden: Tensor, log_z: Tensor, edge_prob: Tensor) -> tuple[Tensor, Tensor]:
        # hidden: [N, D, H2, W2], log_z: [N, 1, H2, W2], edge_prob: [N, 1, H2, W2]
        n, d, h2, w2 = hidden.shape
        kk = self.k * self.k
        x = self.norm(hidden)
        q = self.q_proj(x)  # [N, D/2, H2, W2]
        k = self.k_proj(x)
        v = self.v_proj(x)

        k_unf = F.unfold(F.pad(k, (self.pad,) * 4, mode="replicate"), self.k).reshape(n, d // 2, kk, h2, w2)
        v_unf = F.unfold(F.pad(v, (self.pad,) * 4, mode="replicate"), self.k).reshape(n, d, kk, h2, w2)
        lz_unf = F.unfold(F.pad(log_z, (self.pad,) * 4, mode="replicate"), self.k).reshape(n, 1, kk, h2, w2)
        e_unf = F.unfold(F.pad(edge_prob, (self.pad,) * 4, mode="replicate"), self.k).reshape(n, 1, kk, h2, w2)

        sim = (q[:, :, None] * k_unf).sum(dim=1) / math.sqrt(max(d // 2, 1))  # [N, KK, H2, W2]
        dz_abs = (lz_unf[:, 0] - log_z[:, 0:1]).abs()
        affinity = sim - F.softplus(self.depth_sigma) * dz_abs - F.softplus(self.edge_penalty) * e_unf[:, 0]
        # Keep the center pixel unpenalized by edge so every pixel has a finite fallback.
        center_idx = kk // 2
        affinity[:, center_idx] = sim[:, center_idx]
        weights = F.softmax(affinity, dim=1)  # [N, KK, H2, W2]

        agg_v = (v_unf * weights[:, None]).sum(dim=2)  # [N, D, H2, W2]
        agg_lz = (lz_unf[:, 0] * weights).sum(dim=1, keepdim=True)  # [N, 1, H2, W2]
        lz_diff = agg_lz - log_z
        lz_feat = self.dz_embed(torch.cat((lz_diff, edge_prob), dim=1))
        hidden = hidden + self.fuse(torch.cat((agg_v, lz_feat), dim=1))
        # Bounded log-depth residual; zero at step 0.
        delta_lz = self.delta_head(hidden).tanh() * 0.5
        return hidden, delta_lz


class EdgeIsolatedBilateralRefiner(nn.Module):
    """Zero-initialized bilateral edge-aware depth refiner (pure PyTorch)."""

    def __init__(self, embed_dim: int, hidden_dim: int = 64, iterations: int = 3, chunk_size: int = 2,
                 use_checkpoint: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.iterations = iterations
        self.chunk_size = max(1, int(chunk_size))
        self.use_checkpoint = bool(use_checkpoint)
        c1 = max(16, hidden_dim // 2)
        groups = 8 if hidden_dim % 8 == 0 else 1

        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1, bias=False),
            nn.GroupNorm(max(1, math.gcd(c1, 8)), c1),
            nn.GELU(),
            nn.Conv2d(c1, hidden_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
        )
        self.vit_proj = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, hidden_dim),
        )
        # 6 geometric cues at H/2: centered log_z, log_conf, edge_prob, log1p(jump), rx, ry.
        self.geom_proj = nn.Sequential(
            nn.Conv2d(6, hidden_dim, 3, padding=1),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
        )
        self.init_fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim, 1),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
        )
        self.steps = nn.ModuleList([_BilateralStep(hidden_dim, kernel_size=5) for _ in range(iterations)])
        self.upsample_mask = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 9 * 4, 1),
        )

    @staticmethod
    def _convex_up2(scalar_n1hw: Tensor, mask_n36hw: Tensor) -> Tensor:
        n, _, h2, w2 = scalar_n1hw.shape
        vals = F.unfold(F.pad(scalar_n1hw, (1, 1, 1, 1), mode="replicate"), 3).reshape(n, 9, 1, 1, h2, w2)
        weights = mask_n36hw.reshape(n, 9, 2, 2, h2, w2).softmax(dim=1)
        out = (vals * weights).sum(dim=1)  # [N, 2, 2, H2, W2]
        return out.permute(0, 3, 1, 4, 2).reshape(n, 1, h2 * 2, w2 * 2)

    def _refine_chunk(
        self,
        img_slice: Tensor,
        z_slice: Tensor,
        conf_slice: Tensor,
        K_slice: Tensor,
        c2w_slice: Tensor,
        valid_slice: Tensor,
        vit_slice: Tensor,
        gx: Tensor,
        gy: Tensor,
        patch_grid: tuple[int, int],
        pad_hw: tuple[int, int],
    ) -> Tensor:
        m, H, W = z_slice.shape
        hp, wp = patch_grid
        pad_h, pad_w = pad_hw
        h2, w2 = (H + pad_h) // 2, (W + pad_w) // 2
        z_safe = z_slice.clamp_min(1e-4)

        with torch.no_grad():
            bp_c = unproject_depth(z_safe.detach()[None], K_slice.detach()[None], c2w_slice.detach()[None])[0]
            edge_c, jump_c = compute_depth_normal_edge(bp_c, c2w_slice, z_safe)

        img_c = img_slice * 2.0 - 1.0
        if pad_h or pad_w:
            img_c = F.pad(img_c, (0, pad_w, 0, pad_h), mode="replicate")
            z_pad = F.pad(z_safe[:, None], (0, pad_w, 0, pad_h), mode="replicate")
            conf_pad = F.pad(conf_slice[:, None], (0, pad_w, 0, pad_h), mode="replicate")
            edge_pad = F.pad(edge_c[:, None].float(), (0, pad_w, 0, pad_h), mode="replicate")
            jump_pad = F.pad(jump_c[:, None], (0, pad_w, 0, pad_h), mode="replicate")
        else:
            z_pad = z_safe[:, None]
            conf_pad = conf_slice[:, None]
            edge_pad = edge_c[:, None].float()
            jump_pad = jump_c[:, None]

        lz_half = F.avg_pool2d(z_pad.detach().log(), 2, 2)
        lz_med = lz_half.flatten(1).median(dim=1).values[:, None, None, None]
        lz_centered = (lz_half - lz_med).clamp(-5.0, 5.0)
        conf_half = F.avg_pool2d(conf_pad.detach().clamp(1.0, 1e4).log(), 2, 2)
        edge_half = F.max_pool2d(edge_pad.detach(), 2, 2)
        jump_half = F.avg_pool2d(torch.log1p(jump_pad.detach().clamp(0.0, 10.0)), 2, 2)

        fx = K_slice[:, 0, 0].detach().clamp_min(1.0)[:, None, None, None]
        fy = K_slice[:, 1, 1].detach().clamp_min(1.0)[:, None, None, None]
        cx = K_slice[:, 0, 2].detach()[:, None, None, None]
        cy = K_slice[:, 1, 2].detach()[:, None, None, None]
        rx = ((gx[None, None] - cx) / fx).clamp(-5.0, 5.0).expand(m, 1, h2, w2)
        ry = ((gy[None, None] - cy) / fy).clamp(-5.0, 5.0).expand(m, 1, h2, w2)

        f_rgb = self.rgb_stem(img_c)
        f_vit = self.vit_proj(vit_slice).transpose(1, 2).reshape(m, self.hidden_dim, hp, wp)
        f_vit = F.interpolate(f_vit, (h2, w2), mode="bilinear", align_corners=False)
        f_geom = self.geom_proj(torch.cat((lz_centered, conf_half, edge_half, jump_half, rx, ry), dim=1))
        hidden = self.init_fuse(torch.cat((f_rgb, f_vit, f_geom), dim=1))

        cur_lz = lz_half
        total_delta = torch.zeros_like(lz_half)
        do_ckpt = self.use_checkpoint and self.training and torch.is_grad_enabled()
        for step_mod in self.steps:
            if do_ckpt:
                hidden, dlz = checkpoint_fn(step_mod, hidden, cur_lz, edge_half, use_reentrant=False)
            else:
                hidden, dlz = step_mod(hidden, cur_lz, edge_half)
            total_delta = (total_delta + dlz).clamp(-1.5, 1.5)
            cur_lz = lz_half + total_delta

        up_mask = self.upsample_mask(hidden)
        delta_full = self._convex_up2(total_delta, up_mask)[:, 0, :H, :W]
        delta_full = torch.where(valid_slice[:, None, None], delta_full, torch.zeros_like(delta_full))
        return z_safe * torch.exp(delta_full.clamp(-1.5, 1.5))

    def forward(
        self,
        images: Tensor,
        depth: Tensor,
        depth_conf: Tensor,
        K: Tensor,
        c2w: Tensor,
        observation_valid: Tensor,
        vit_patches: Tensor,
        patch_grid: tuple[int, int],
    ) -> Tensor:
        """Return refined strictly-positive depth ``[B, S, H, W]``."""
        b, s_cnt, H, W = depth.shape
        hp, wp = patch_grid
        total = b * s_cnt
        pad_h = H % 2
        pad_w = W % 2
        h2, w2 = (H + pad_h) // 2, (W + pad_w) // 2

        img_flat = images.reshape(total, 3, H, W).float()
        z_flat = depth.reshape(total, H, W).float()
        conf_flat = depth_conf.reshape(total, H, W).float()
        K_flat = K.reshape(total, 3, 3).float()
        c2w_flat = c2w.reshape(total, 4, 4).float()
        valid_flat = observation_valid.reshape(total).bool()
        vit_flat = vit_patches.reshape(total, hp * wp, -1).float()

        with torch.autocast(device_type=depth.device.type, enabled=False):
            ys = ((torch.arange(h2, device=depth.device, dtype=torch.float32) + 0.5) * 2.0 - 0.5)
            xs = ((torch.arange(w2, device=depth.device, dtype=torch.float32) + 0.5) * 2.0 - 0.5)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")

            do_ckpt = self.use_checkpoint and self.training and torch.is_grad_enabled()
            outputs = []
            for start in range(0, total, self.chunk_size):
                stop = min(start + self.chunk_size, total)
                chunk_args = (
                    img_flat[start:stop],
                    z_flat[start:stop],
                    conf_flat[start:stop],
                    K_flat[start:stop],
                    c2w_flat[start:stop],
                    valid_flat[start:stop],
                    vit_flat[start:stop],
                    gx,
                    gy,
                    patch_grid,
                    (pad_h, pad_w),
                )
                if do_ckpt:
                    refined_c = checkpoint_fn(self._refine_chunk, *chunk_args, use_reentrant=False)
                else:
                    refined_c = self._refine_chunk(*chunk_args)
                outputs.append(refined_c)

            refined = torch.cat(outputs, dim=0).reshape(b, s_cnt, H, W)
        return refined
