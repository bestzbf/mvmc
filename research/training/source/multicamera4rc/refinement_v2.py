"""Tier 2.1: High-resolution (H/4) surface-guided residual trajectory refiner.

Motivated directly by the Tier 0 diagnostic findings:
1. Current H/14 (14 px) refinement hits a ~12-14 px median 2D reprojection floor.
   Fusing a lightweight H/4 RGBEncoder with upsampled ViT features restores
   fine texture alignment on a 4 px lattice with 4x convex upsampling.
2. Off-edge predicted ``base_points`` are 3-5x more accurate than open-loop
   tracks, while ``depth_normal_edge`` pixels carry 5.9x error on DexYCB.
   We locate each target view's local H/4 correlation peak, sample both
   ``base_points`` and strict 4-corner ``depth_normal_edge`` flags at the peak,
   and pool views with soft edge down-weighting (never hard-dropping the only
   visible view as on Panoptic silhouettes).
3. A zero-initialized hybrid update combines multi-view surface pull (for
   visible off-edge points) with a free 3D residual (for occluded points),
   guaranteeing exact zero initial correction at step 0.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_fn

from .edges import compute_depth_normal_edge, sample_edge_4corner
from .embeddings import SinusoidalFrameEmbedding
from .metadata import gather_observations
from .refinement import TemporalUpdate, convex_upsample


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = 8 if channels % 8 == 0 else max(1, math.gcd(channels, 4))
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class HighResMatchEncoder(nn.Module):
    """Lightweight RGB texture encoder at stride 4 (or 2) for local correlation."""

    def __init__(self, out_dim: int, stride: int = 4):
        super().__init__()
        if stride not in (2, 4):
            raise ValueError("HighResMatchEncoder stride must be 2 or 4")
        self.stride = stride
        c1 = max(16, out_dim // 4)
        c2 = max(32, out_dim // 2)
        layers: list[nn.Module] = [
            nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False),
            _ResBlock(c1),
        ]
        if stride == 4:
            layers.extend([
                nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
                _ResBlock(c2),
                _ResBlock(c2),
                nn.Conv2d(c2, out_dim, 1, bias=False),
            ])
        else:
            layers.append(nn.Conv2d(c1, out_dim, 1, bias=False))
        layers.extend([
            _ResBlock(out_dim),
            _ResBlock(out_dim),
        ])
        self.encoder = nn.Sequential(*layers)

    def forward(self, images: Tensor) -> Tensor:
        # images: [N, 3, H_pad, W_pad] in [0, 1]
        x = images.float() * 2.0 - 1.0
        return self.encoder(x)


def _pad_hw(tensor_nchw: Tensor, stride: int) -> tuple[Tensor, int, int]:
    h, w = tensor_nchw.shape[-2:]
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride
    if pad_h or pad_w:
        tensor_nchw = F.pad(tensor_nchw, (0, pad_w, 0, pad_h), mode="replicate")
    return tensor_nchw, h + pad_h, w + pad_w


def _slog(x: Tensor) -> Tensor:
    return x.sign() * torch.log1p(x.abs())


class TrajectoryRefinerV2(nn.Module):
    """High-resolution surface-guided multi-view trajectory refiner."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.return_matching_evidence = False
        self.return_iterations = False
        self.use_checkpoint = bool(config.gradient_checkpointing)
        d = config.refinement_dim
        s = config.refinement_stride
        self.stride = s
        self.chunk_size = config.refinement_chunk_size or 4096

        self.feature_projection = nn.Sequential(
            nn.LayerNorm(2 * config.embed_dim),
            nn.Linear(2 * config.embed_dim, d),
        )
        self.rgb_encoder = HighResMatchEncoder(d, stride=s)
        self.rgb_fuse_proj = nn.Conv2d(d, d, 1)
        nn.init.zeros_(self.rgb_fuse_proj.weight)
        nn.init.zeros_(self.rgb_fuse_proj.bias)
        groups = 8 if d % 8 == 0 else 1
        self.fuse_norm = nn.GroupNorm(groups, d)

        self.motion_projection = nn.Conv2d(config.dpt_features // 2, d, 1)
        self.time_embedding = SinusoidalFrameEmbedding(d)
        self.time_projection = nn.Linear(d, d)

        correlations = config.refinement_levels * (2 * config.refinement_radius + 1) ** 2
        # 19 base geometry/jacobian cues + 12 surface/peak/edge cues = 31.
        self.view_encoder = nn.Sequential(
            nn.Linear(correlations + 31, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.view_gate = nn.Linear(d, 1)
        # Learnable soft penalty applied to depth_normal_edge target views.
        self.edge_penalty = nn.Parameter(torch.tensor(1.5))

        self.state_encoder = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.temporal = TemporalUpdate(d, config.refinement_heads)
        self.update = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d),
        )

        # Free 3D occlusion-safe residual head (zero-initialized).
        self.delta_head = nn.Linear(d, 3)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        # Surface-pull visibility/confidence gate + zero-init gain for exact step-0 identity.
        self.surf_gate = nn.Linear(d, 1)
        nn.init.zeros_(self.surf_gate.weight)
        nn.init.zeros_(self.surf_gate.bias)
        self.surf_pull_gain = nn.Parameter(torch.zeros(()))

        self.upsample_mask = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, 9 * s * s, 1),
        )

        r = config.refinement_radius
        y, x = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
        self.register_buffer("offsets", torch.stack((x, y), -1).reshape(-1, 2).float(), persistent=False)

    def prepare(self, patches: Tensor, patch_grid: tuple[int, int], images: Tensor | None = None) -> Tensor:
        """Fuse upsampled ViT patch features with H/4 RGBEncoder descriptors."""
        b, s_cnt, _, _ = patches.shape
        hp, wp = patch_grid
        d = self.config.refinement_dim
        vit = self.feature_projection(patches.float()).transpose(-1, -2).reshape(b * s_cnt, d, hp, wp)
        if images is None:
            h_img = hp * self.config.patch_size
            w_img = wp * self.config.patch_size
            h_r = (h_img + self.stride - 1) // self.stride
            w_r = (w_img + self.stride - 1) // self.stride
            vit_up = F.interpolate(vit, (h_r, w_r), mode="bilinear", align_corners=False)
            return self.fuse_norm(vit_up).reshape(b, s_cnt, d, h_r, w_r)

        h_img, w_img = images.shape[-2:]
        img_flat = images.reshape(b * s_cnt, 3, h_img, w_img)
        img_pad, h_pad, w_pad = _pad_hw(img_flat, self.stride)
        h_r, w_r = h_pad // self.stride, w_pad // self.stride

        # Sample ViT grid at exact H/stride pixel centers so non-divisible H/W stay aligned.
        ys = ((torch.arange(h_r, device=vit.device, dtype=torch.float32) + 0.5) * self.stride - 0.5)
        xs = ((torch.arange(w_r, device=vit.device, dtype=torch.float32) + 0.5) * self.stride - 0.5)
        gy, gx = torch.meshgrid(
            2.0 * (ys + 0.5) / h_img - 1.0,
            2.0 * (xs + 0.5) / w_img - 1.0,
            indexing="ij",
        )
        grid = torch.stack((gx, gy), dim=-1)[None].expand(b * s_cnt, -1, -1, -1)
        vit_up = F.grid_sample(vit, grid, mode="bilinear", padding_mode="border", align_corners=False)
        rgb_feat = self.rgb_encoder(img_pad)
        fused = self.fuse_norm(vit_up + self.rgb_fuse_proj(rgb_feat))
        return fused.reshape(b, s_cnt, d, h_r, w_r)

    @staticmethod
    def scene_scale(depth: Tensor, observation_valid: Tensor) -> Tensor:
        values = []
        with torch.no_grad():
            for b in range(len(depth)):
                z = depth[b, observation_valid[b]].float()
                z = z[torch.isfinite(z) & (z > 0)]
                values.append(z.median().clamp_min(1e-4) if z.numel() else depth.new_tensor(1.0))
        return torch.stack(values)

    def prepare_pyramid(self, target: Tensor) -> tuple[Tensor, ...]:
        d, h, w = target.shape[-3:]
        target = target.reshape(-1, d, h, w)
        return tuple(
            F.normalize(
                target if level == 0 else F.interpolate(
                    target,
                    (max(1, h // (2 ** level)), max(1, w // (2 ** level))),
                    mode="bilinear",
                    align_corners=False,
                ),
                dim=1,
            )
            for level in range(self.config.refinement_levels)
        )

    @staticmethod
    def prepare_surface(base_points: Tensor, c2w: Tensor, depth: Tensor) -> tuple[Tensor, Tensor]:
        """Precompute detached depth_normal_edge masks and jump ratios once per decode."""
        return compute_depth_normal_edge(base_points, c2w, depth)

    def matching_evidence(
        self,
        points: Tensor,
        source_chunk: Tensor,
        target_pyramid: tuple[Tensor, ...],
        target_base: Tensor,
        target_depth: Tensor,
        target_conf: Tensor,
        target_edge: Tensor,
        target_jump: Tensor,
        target_K: Tensor,
        target_c2w: Tensor,
        observation_valid: Tensor,
        same_camera: Tensor,
        scale: Tensor,
        image_hw: tuple[int, int],
        padded_hw: tuple[int, int],
        return_logits: bool = False,
    ):
        """Compute multi-scale H/4 correlation + peak-sampled surface evidence for a pixel chunk."""
        b, u, n, _ = points.shape
        c = target_depth.shape[2]
        d = source_chunk.shape[-1]
        H, W = image_hw
        H_pad, W_pad = padded_hw
        buc = b * u * c

        with torch.no_grad():
            p_det = points.detach().float()
            c2w_d = target_c2w.detach().float()
            K_d = target_K.detach().float()
            relative = p_det[:, :, None] - c2w_d[..., None, :3, 3]
            pc = torch.einsum("bucni,bucij->bucnj", relative, c2w_d[..., :3, :3])
            finite = torch.isfinite(pc).all(-1)
            pc = torch.nan_to_num(pc)
            z = pc[..., 2]
            uvw = torch.einsum("bucni,bucji->bucnj", pc, K_d)
            uv = uvw[..., :2] / z[..., None].clamp_min(1e-6)

            # Grid on exact image canvas [H, W] for geometry sampling.
            grid_img = torch.stack((
                2.0 * (uv[..., 0] + 0.5) / W - 1.0,
                2.0 * (uv[..., 1] + 0.5) / H - 1.0,
            ), -1)
            grid_img = torch.nan_to_num(grid_img).clamp(-1e4, 1e4)

            # Grid on padded pyramid canvas [H_pad, W_pad] so feature centers match stride lattice.
            grid_feat = torch.stack((
                2.0 * (uv[..., 0] + 0.5) / W_pad - 1.0,
                2.0 * (uv[..., 1] + 0.5) / H_pad - 1.0,
            ), -1)
            grid_feat = torch.nan_to_num(grid_feat).clamp(-1e4, 1e4)

            eligible = finite & (z > 1e-6) & observation_valid[..., None]
            centre = eligible & (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1)
            centre = centre & (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1)

        descriptor = F.normalize(source_chunk.float(), dim=-1)[:, None, None, :, None, :]
        correlations, supports = [], []
        level0_logits, level0_support = None, None
        for lvl, feature in enumerate(target_pyramid):
            lh, lw = feature.shape[-2:]
            offsets = self.offsets.to(grid_feat) * grid_feat.new_tensor((2.0 / lw, 2.0 / lh))
            window = grid_feat[..., None, :] + offsets
            support = eligible[..., None] & (window.abs() <= 1.0).all(-1)
            samples = F.grid_sample(feature, window.reshape(buc, n, -1, 2), align_corners=False)
            samples = samples.reshape(b, u, c, d, n, -1).permute(0, 1, 2, 4, 5, 3)
            score = (samples * descriptor).sum(-1).masked_fill(~support, -1.0)
            correlations.append(score)
            supports.append(support.any(-1))
            if lvl == 0:
                level0_logits = score
                level0_support = support

        supported = torch.stack(supports).any(0)

        with torch.no_grad():
            # Soft-argmax correlation peak at finest level (H/stride).
            l0_masked = level0_logits.detach().masked_fill(~level0_support, -1e4)
            probs = F.softmax(10.0 * l0_masked, dim=-1)
            probs = torch.where(level0_support.any(-1, keepdim=True), probs, torch.zeros_like(probs))
            offsets_px = self.offsets.to(uv) * float(self.stride)
            peak_delta_uv = (probs[..., None] * offsets_px).sum(dim=-2)
            peak_uv = uv + peak_delta_uv
            peak_in_bounds = (
                eligible
                & level0_support.any(-1)
                & (peak_uv[..., 0] >= 0) & (peak_uv[..., 0] <= W - 1)
                & (peak_uv[..., 1] >= 0) & (peak_uv[..., 1] <= H - 1)
            )
            peak_grid_img = torch.stack((
                2.0 * (peak_uv[..., 0] + 0.5) / W - 1.0,
                2.0 * (peak_uv[..., 1] + 0.5) / H - 1.0,
            ), -1)
            peak_grid_img = torch.nan_to_num(peak_grid_img).clamp(-1e4, 1e4)

            peak_score = level0_logits.detach().max(dim=-1).values
            peak_entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)

            depth_flat = target_depth.detach().reshape(buc, 1, H, W).float()
            conf_flat = target_conf.detach().reshape(buc, 1, H, W).float()
            jump_flat = target_jump.detach().reshape(buc, 1, H, W).float()
            edge_flat = target_edge.detach().reshape(buc, H, W).bool()
            base_flat = target_base.detach().reshape(buc, H, W, 3).permute(0, 3, 1, 2).float()

            g_c = grid_img.reshape(buc, n, 1, 2)
            g_p = peak_grid_img.reshape(buc, n, 1, 2)

            z_c = F.grid_sample(depth_flat, g_c, align_corners=False, padding_mode="border").reshape(b, u, c, n)
            conf_c = F.grid_sample(conf_flat, g_c, align_corners=False, padding_mode="border").reshape(b, u, c, n)
            base_c = F.grid_sample(base_flat, g_c, align_corners=False, padding_mode="border")
            base_c = base_c.reshape(b, u, c, 3, n).permute(0, 1, 2, 4, 3)
            _, edge_c = sample_edge_4corner(edge_flat, g_c)
            edge_c = edge_c.reshape(b, u, c, n)

            z_p = F.grid_sample(depth_flat, g_p, align_corners=False, padding_mode="border").reshape(b, u, c, n)
            jump_p = F.grid_sample(jump_flat, g_p, align_corners=False, padding_mode="border").reshape(b, u, c, n)
            base_p = F.grid_sample(base_flat, g_p, align_corners=False, padding_mode="border")
            base_p = base_p.reshape(b, u, c, 3, n).permute(0, 1, 2, 4, 3)
            _, edge_p = sample_edge_4corner(edge_flat, g_p)
            edge_p = edge_p.reshape(b, u, c, n)

            base_p_finite = torch.isfinite(base_p).all(-1) & torch.isfinite(z_p) & (z_p > 1e-6)
            base_c = torch.nan_to_num(base_c)
            base_p = torch.nan_to_num(base_p)
            valid_surf = peak_in_bounds & base_p_finite

            divisor = scale[:, None, None, None]
            xyz = _slog(pc / divisor[..., None]).clamp(-10, 10)
            dz_c = _slog((z_c - z) / divisor).clamp(-10, 10)
            dz_p = _slog((z_p - z) / divisor).clamp(-10, 10)
            surf_res_c = _slog((base_c - p_det[:, :, None]) / divisor[..., None]).clamp(-10, 10)
            surf_res_p = _slog((base_p - p_det[:, :, None]) / divisor[..., None]).clamp(-10, 10)

            rotation = c2w_d[..., :3, :3]
            fx = K_d[..., 0, 0].clamp_min(1e-6)
            fy = K_d[..., 1, 1].clamp_min(1e-6)
            ju = rotation[..., None, :, 0] * (z / fx[..., None] / divisor)[..., None] * float(self.stride)
            jv = rotation[..., None, :, 1] * (z / fy[..., None] / divisor)[..., None] * float(self.stride)
            jz = relative / divisor[..., None]
            jacobian = _slog(torch.cat((ju, jv, jz), -1)).clamp(-10, 10)

            geometry = torch.cat((
                xyz,
                grid_img.clamp(-2, 2),
                dz_c[..., None],
                conf_c.clamp(1.0, 1e4).log()[..., None],
                centre[..., None].float(),
                supported[..., None].float(),
                same_camera[:, None, :, None, None].expand(b, u, c, n, 1).float(),
                jacobian,
                surf_res_c,
                surf_res_p,
                dz_p[..., None],
                peak_score[..., None].clamp(-2, 2),
                peak_entropy[..., None].clamp(0, 10),
                edge_c[..., None],
                edge_p[..., None],
                torch.log1p(jump_p.clamp(0, 10))[..., None],
            ), dim=-1)

        evidence = self.view_encoder(torch.cat((*correlations, geometry), dim=-1))

        # Soft edge-aware multi-view attention: prefer clean off-edge views when
        # multiple views observe the point, without discarding the sole visible view.
        raw_logits = self.view_gate(evidence).squeeze(-1) - F.softplus(self.edge_penalty) * edge_p
        has_any = supported.any(dim=2, keepdim=True)
        att_logits = raw_logits.masked_fill(~supported, -1e4)
        weights = F.softmax(att_logits, dim=2) * supported.float()
        weights = torch.where(has_any, weights, torch.zeros_like(weights))
        pooled = (evidence * weights[..., None]).sum(dim=2)

        # Consensus target surface point over valid peak-sampled views.
        has_surf = valid_surf.any(dim=2, keepdim=True)
        surf_logits = raw_logits.masked_fill(~valid_surf, -1e4)
        surf_weights = F.softmax(surf_logits, dim=2) * valid_surf.float()
        surf_weights = torch.where(has_surf, surf_weights, torch.zeros_like(surf_weights))
        target_surf = (base_p * surf_weights[..., None]).sum(dim=2)

        matching = None
        if return_logits:
            matching = (level0_logits, uv.detach(), level0_support.detach())
        return pooled, target_surf, has_surf.squeeze(2), supported.float().mean((1, 2, 3)), matching

    def _refine_iter_step(
        self,
        hidden: Tensor,
        correction: Tensor,
        init_c: Tensor,
        anchor_c: Tensor,
        src_c: Tensor,
        target_pyramid: tuple[Tensor, ...],
        target_base: Tensor,
        target_depth: Tensor,
        target_conf: Tensor,
        target_edge: Tensor,
        target_jump: Tensor,
        target_K: Tensor,
        target_c2w: Tensor,
        target_valid: Tensor,
        same_camera: Tensor,
        time_valid: Tensor,
        anchor_slot: Tensor,
        scale: Tensor,
        pull_gain: Tensor,
        image_hw: tuple[int, int],
        padded_hw: tuple[int, int],
        need_match: bool,
    ) -> tuple[Tensor, ...]:
        b, u, n_c, _ = init_c.shape
        current = init_c + correction
        xyz = torch.cat((
            current.detach() - anchor_c.detach()[:, None],
            anchor_c.detach()[:, None].expand_as(current),
        ), dim=-1) / scale[:, None, None, None]
        state = _slog(xyz).clamp(-10, 10)

        evidence = torch.zeros_like(hidden)
        target_surf = current.detach()
        has_surf = torch.zeros((b, u, n_c), dtype=torch.bool, device=init_c.device)
        sup_c = init_c.new_zeros(b)
        m_out = None
        if self.config.refinement_matching:
            evidence, target_surf, has_surf, sup_c, m_out = self.matching_evidence(
                current, src_c, target_pyramid, target_base, target_depth, target_conf,
                target_edge, target_jump, target_K, target_c2w, target_valid,
                same_camera, scale, image_hw, padded_hw, return_logits=need_match,
            )

        hidden = hidden + evidence + self.state_encoder(state)
        if self.config.refinement_temporal:
            hidden = self.temporal(hidden, time_valid)
        hidden = (hidden + self.update(hidden)) * time_valid[:, :, None, None]

        limit = scale[:, None, None, None] * self.config.refinement_max_update
        free_step = self.delta_head(hidden).tanh() * limit

        raw_pull = target_surf - current.detach()
        pull_norm = raw_pull.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        clipped_pull = raw_pull * (limit / pull_norm).clamp_max(1.0)
        surf_g = torch.sigmoid(self.surf_gate(hidden)) * pull_gain * has_surf[..., None].float()
        step = free_step + surf_g * clipped_pull
        step = step - gather_observations(step, anchor_slot)[:, None]
        correction = correction + step * time_valid[:, :, None, None]
        if m_out is not None:
            return hidden, correction, sup_c, m_out[0], m_out[1], m_out[2]
        return hidden, correction, sup_c

    def _refine_pixel_chunk(
        self,
        init_c: Tensor,
        anchor_c: Tensor,
        src_c: Tensor,
        feat_c: Tensor,
        time_emb: Tensor,
        target_pyramid: tuple[Tensor, ...],
        target_base: Tensor,
        target_depth: Tensor,
        target_conf: Tensor,
        target_edge: Tensor,
        target_jump: Tensor,
        target_K: Tensor,
        target_c2w: Tensor,
        target_valid: Tensor,
        same_camera: Tensor,
        time_valid: Tensor,
        anchor_slot: Tensor,
        scale: Tensor,
        pull_gain: Tensor,
        image_hw: tuple[int, int],
        padded_hw: tuple[int, int],
    ) -> tuple[Tensor, ...]:
        hidden = feat_c + src_c[:, None] + time_emb[:, :, None]
        correction = torch.zeros_like(init_c)
        k_iters = self.config.refinement_iterations
        do_ckpt = self.use_checkpoint and self.training and torch.is_grad_enabled()
        sup_c = init_c.new_zeros(init_c.shape[0])
        saved_iters = []
        m_tensors = None

        for it in range(k_iters):
            need_match = self.return_matching_evidence and (it == k_iters - 1)
            step_args = (
                hidden, correction, init_c, anchor_c, src_c,
                target_pyramid, target_base, target_depth, target_conf,
                target_edge, target_jump, target_K, target_c2w, target_valid,
                same_camera, time_valid, anchor_slot, scale, pull_gain,
                image_hw, padded_hw, need_match,
            )
            res = (checkpoint_fn(self._refine_iter_step, *step_args, use_reentrant=False)
                   if do_ckpt else self._refine_iter_step(*step_args))
            hidden, correction, sup_c = res[0], res[1], res[2]
            if need_match and len(res) > 3:
                m_tensors = res[3:]
            if self.return_iterations and it < k_iters - 1:
                saved_iters.append(correction)

        outs = [correction, sup_c]
        if self.return_iterations and k_iters > 1:
            outs.append(torch.stack(saved_iters, dim=0))
        else:
            outs.append(correction.new_empty(0))
        if m_tensors is not None:
            outs.extend(m_tensors)
        return tuple(outs)

    def forward(
        self,
        trajectory: Tensor,
        motion_features: Tensor,
        source_features: Tensor,
        target_features: Tensor,
        target_depth: Tensor,
        target_conf: Tensor,
        target_K: Tensor,
        target_c2w: Tensor,
        target_valid: Tensor,
        same_camera: Tensor,
        times: Tensor,
        time_valid: Tensor,
        anchor_slot: Tensor,
        scale: Tensor,
        target_pyramid=None,
        *,
        target_base: Tensor | None = None,
        target_edge: Tensor | None = None,
        target_jump: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, u, H, W, _ = trajectory.shape
        h_r, w_r = source_features.shape[-2:]
        h_pad, w_pad = h_r * self.stride, w_r * self.stride
        n, d = h_r * w_r, self.config.refinement_dim

        # Replicate-pad trajectory and motion features to exact stride multiple before pooling to (h_r, w_r).
        traj_nchw, _, _ = _pad_hw(trajectory.permute(0, 1, 4, 2, 3).reshape(b * u, 3, H, W), self.stride)
        coarse = F.avg_pool2d(traj_nchw, kernel_size=self.stride, stride=self.stride)
        initial = coarse.reshape(b, u, 3, n).permute(0, 1, 3, 2)
        anchor = gather_observations(initial, anchor_slot)

        mf_nchw, _, _ = _pad_hw(motion_features.reshape(b * u, -1, H, W), self.stride)
        mf_pool = F.avg_pool2d(mf_nchw, kernel_size=self.stride, stride=self.stride)
        feature_all = self.motion_projection(mf_pool).reshape(b, u, d, n).permute(0, 1, 3, 2)

        source_all = source_features.flatten(-2).transpose(-1, -2)  # [B, N, D]
        source_time = gather_observations(times, anchor_slot)
        time_emb = self.time_projection(self.time_embedding(times - source_time[:, None]).float())

        if target_pyramid is None:
            target_pyramid = self.prepare_pyramid(target_features)
        if target_base is None:
            from .geometry import unproject_depth
            c_cnt = target_depth.shape[2]
            target_base = unproject_depth(
                target_depth.detach().reshape(b * u, c_cnt, H, W),
                target_K.detach().reshape(b * u, c_cnt, 3, 3),
                target_c2w.detach().reshape(b * u, c_cnt, 4, 4),
            ).reshape(b, u, c_cnt, H, W, 3)
        if target_edge is None or target_jump is None:
            target_edge, target_jump = self.prepare_surface(target_base, target_c2w, target_depth)

        k_iters = self.config.refinement_iterations
        pull_gain = torch.tanh(self.surf_pull_gain)
        do_ckpt = self.use_checkpoint and self.training and torch.is_grad_enabled() and (n > self.chunk_size)

        corr_chunks = []
        iter_chunks = [[] for _ in range(k_iters - 1)] if (self.return_iterations and k_iters > 1) else None
        match_logits_chunks, match_uv_chunks, match_sup_chunks = [], [], []
        support_acc = trajectory.new_zeros(b)
        total_pts = 0

        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            n_c = stop - start
            chunk_args = (
                initial[:, :, start:stop],
                anchor[:, start:stop],
                source_all[:, start:stop],
                feature_all[:, :, start:stop],
                time_emb,
                target_pyramid,
                target_base,
                target_depth,
                target_conf,
                target_edge,
                target_jump,
                target_K,
                target_c2w,
                target_valid,
                same_camera,
                time_valid,
                anchor_slot,
                scale,
                pull_gain,
                (H, W),
                (h_pad, w_pad),
            )
            res = (checkpoint_fn(self._refine_pixel_chunk, *chunk_args, use_reentrant=False)
                   if do_ckpt else self._refine_pixel_chunk(*chunk_args))
            correction, sup_c, iter_stack = res[0], res[1], res[2]
            corr_chunks.append(correction)
            support_acc = support_acc + sup_c * n_c
            if iter_chunks is not None and iter_stack.numel():
                for it in range(k_iters - 1):
                    iter_chunks[it].append(iter_stack[it])
            if len(res) > 3:
                match_logits_chunks.append(res[3])
                match_uv_chunks.append(res[4])
                match_sup_chunks.append(res[5])
            total_pts += n_c

        full_corr = torch.cat(corr_chunks, dim=2)  # [B, U, N, 3]
        mask = self.upsample_mask(source_features)
        dense_pad = convex_upsample(full_corr.reshape(b, u, h_r, w_r, 3), mask, self.stride)
        dense = dense_pad[:, :, :H, :W, :]

        out = dict(
            correction=dense,
            match_fraction=(support_acc / max(total_pts, 1)).detach(),
            correction_relative_norm=(full_corr.detach().norm(dim=-1) / scale[:, None, None]).mean((1, 2)),
        )
        if iter_chunks is not None and k_iters > 1:
            iter_dense = []
            for it in range(k_iters - 1):
                c_it = torch.cat(iter_chunks[it], dim=2).reshape(b, u, h_r, w_r, 3)
                d_it = convex_upsample(c_it, mask, self.stride)[:, :, :H, :W, :]
                iter_dense.append(d_it)
            out["iteration_corrections"] = torch.stack(iter_dense, dim=1)  # [B, K-1, U, H, W, 3]
        if match_logits_chunks:
            out["matching_logits"] = torch.cat(match_logits_chunks, dim=3)
            out["matching_center_uv"] = torch.cat(match_uv_chunks, dim=3)
            out["matching_support"] = torch.cat(match_sup_chunks, dim=3)
            out["matching_offsets_uv"] = self.offsets.to(trajectory.device) * float(self.stride)
            out["matching_patch_grid"] = (h_r, w_r)
            out["matching_grid_stride"] = (self.stride, self.stride)
        return out
