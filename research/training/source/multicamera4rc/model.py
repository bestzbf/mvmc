"""Multi-camera 4RC: one geometry backbone, per-source world trajectories."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import MultiCamera4RCConfig
from .encoder import MultiCameraEncoder
from .embeddings import SinusoidalFrameEmbedding
from .geometry import (ExtendedCameraDec, decode_camera, unproject_depth,
                       share_camera_intrinsics, replace_pose_intrinsics)
from .metadata import build_metadata, gather_observations, validate_observations
from .motion import MultiViewMotionDecoder, MotionDPT
from .vendor.heads.dualdpt import DualDPT
from .visibility import VisibilityHead


@dataclass
class EncodedScene:
    """Reusable differentiable features; do not reuse a freed graph across training steps."""
    features: list
    geometry: dict
    camera_id: torch.Tensor
    time_idx: torch.Tensor
    observation_valid: torch.Tensor
    image_size: tuple[int, int]
    images: torch.Tensor | None = None


class MultiCamera4RC(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or MultiCamera4RCConfig()
        if isinstance(self.config, dict):
            self.config = MultiCamera4RCConfig.from_dict(self.config)
        cfg = self.config
        d = cfg.embed_dim
        # Names intentionally match the original Arc state_dict prefixes.
        self.backbone = MultiCameraEncoder(
            embed_dim=d, depth=cfg.encoder_depth, num_heads=cfg.encoder_heads,
            out_layers=cfg.out_layers, alt_start=cfg.alt_start,
            img_size=cfg.positional_image_size, patch_size=cfg.patch_size,
            ffn_layer=cfg.ffn_layer, attention_chunk_size=cfg.attention_chunk_size,
            checkpoint=cfg.gradient_checkpointing)
        self.head = DualDPT(dim_in=2*d, output_dim=2, features=cfg.dpt_features,
                            out_channels=cfg.dpt_channels, patch_size=cfg.patch_size)
        self.cam_dec = ExtendedCameraDec(dim_in=2*d)
        self.motion_decoder = MultiViewMotionDecoder(
            embed_dim=d, patch_size=cfg.patch_size, depth=cfg.motion_depth,
            num_heads=cfg.motion_heads, attention_chunk_size=cfg.attention_chunk_size,
            checkpoint=cfg.gradient_checkpointing,
            spatial_adaln=cfg.motion_spatial_adaln)
        self.track_head = MotionDPT(embed_dim=d, features=cfg.dpt_features,
                                   out_channels=cfg.dpt_channels, patch_size=cfg.patch_size)
        self.frame_embedding = SinusoidalFrameEmbedding(d)
        self.target_projection = nn.Linear(d, d, bias=False)
        self.delta_projection = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.target_projection.weight)
        nn.init.zeros_(self.delta_projection.weight)
        self.visibility_head = VisibilityHead(
            motion_feature_dim=cfg.dpt_features//2, patch_feature_dim=d,
            query_chunk_size=cfg.visibility_chunk_size,
            edge_aware=cfg.visibility_edge_aware)
        if cfg.depth_refiner == "bilateral":
            from .depth_refiner import EdgeIsolatedBilateralRefiner
            self.depth_refiner = EdgeIsolatedBilateralRefiner(
                embed_dim=d,
                hidden_dim=cfg.depth_refiner_dim,
                iterations=cfg.depth_refiner_iterations,
                chunk_size=min(2, cfg.geometry_chunk_size or 2),
                use_checkpoint=cfg.gradient_checkpointing,
            )
        else:
            self.depth_refiner = None
        if cfg.refinement_dim:
            if cfg.refinement_version == "v2":
                from .refinement_v2 import TrajectoryRefinerV2
                self.trajectory_refiner = TrajectoryRefinerV2(cfg)
            else:
                from .refinement import TrajectoryRefiner
                self.trajectory_refiner = TrajectoryRefiner(cfg)
        else:
            self.trajectory_refiner = None
        self.return_coarse_trajectory = False
        self.enforce_ablation()
        self.register_load_state_dict_post_hook(self._restore_ablation)

    def can_skip_encode_grad(self) -> bool:
        """True iff every module called inside encode() has requires_grad=False."""
        modules = [self.backbone, self.head, self.cam_dec]
        if self.depth_refiner is not None:
            modules.append(self.depth_refiner)
        return not any(p.requires_grad for m in modules for p in m.parameters())

    @property
    def refinement_active(self):
        return self.trajectory_refiner is not None and self.config.ablation != 'no_refiner'

    def _restore_ablation(self, module, incompatible_keys):
        self.enforce_ablation()

    def enforce_ablation(self):
        """Keep strict checkpoint keys; disabled weights cannot regrow in AdamW.

        Retain the refiner module for checkpoint loading and internal time-grid
        selection, but bypass its computation for the no-refiner experiment.
        """
        mode = self.config.ablation
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                zero = ((mode == 'no_camera_relation' and
                         (name.endswith('camera_relation_weight') or name == 'motion_decoder.camera_bias'))
                        or (mode == 'no_relative_time' and name.startswith('delta_projection.')))
                if zero:
                    parameter.zero_()
                if zero or (mode == 'no_refiner' and name.startswith('trajectory_refiner.')):
                    parameter.requires_grad_(False)

    def _time_origin(self, times, valid):
        if self.config.time_origin == "absolute":
            return torch.zeros_like(times[:, :1])
        # Use every valid observation, never just the current target subset.
        # Keep original frame labels in metadata and preserve all frame gaps.
        return times.masked_fill(~valid, torch.iinfo(times.dtype).max).amin(1, keepdim=True)

    def encode(self, images, camera_id, time_idx, observation_valid=None, *, principal_canvas=None):
        """Encode all observed cameras/times once; images are RGB in [0,1]."""
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape [B,S,3,H,W]")
        h, w = images.shape[-2:]
        p = self.config.patch_size
        if min(h, w) < 2*p or h % p or w % p:
            raise ValueError(f"H and W must be multiples of {p} and at least {2*p}")
        if images.dtype == torch.uint8:
            images = images.float()/255
        elif not images.is_floating_point():
            raise ValueError("images must be uint8 or floating RGB in [0,1]")
        if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("images must be finite RGB in [0,1]; do not ImageNet-normalize twice")
        camera_id = torch.as_tensor(camera_id, device=images.device)
        time_idx = torch.as_tensor(time_idx, device=images.device)
        camera_id, time_idx, valid = validate_observations(camera_id, time_idx, observation_valid)
        if camera_id.shape != images.shape[:2]:
            raise ValueError("camera/time metadata must match images' [B,S] axes")
        features = self.backbone(images, camera_id, time_idx-self._time_origin(time_idx, valid), valid)
        # Regression and camera math remain float32 when the encoder uses AMP.
        with torch.autocast(device_type=images.device.type, enabled=False):
            def geometry_head(*flat):
                taps = [tuple(flat[i:i+3]) for i in range(0, len(flat), 3)]
                return dict(self.head(taps, h, w, patch_start_idx=0,
                                      chunk_size=self.config.geometry_chunk_size))
            flat = tuple(value.float() for tap in features for value in tap)
            geometry = (checkpoint(geometry_head, *flat, use_reentrant=False)
                        if self.config.gradient_checkpointing and torch.is_grad_enabled()
                        else geometry_head(*flat))
            pose = self.cam_dec(features[-1][1].float())
            K, c2w = decode_camera(pose, h, w, principal_canvas=(principal_canvas
                if self.config.principal_point_mode == "crop_original" else None))
            if self.config.intrinsics_sharing == "camera":
                # Native clips have identical preprocessing over time per
                # camera. Undo the optional known integer crop before pooling.
                affine = None
                if principal_canvas is not None:
                    affine = torch.eye(3, device=K.device, dtype=K.dtype).expand_as(K).clone()
                    affine[..., 0, 2] = -principal_canvas[..., 3]
                    affine[..., 1, 2] = -principal_canvas[..., 2]
                K = share_camera_intrinsics(K, camera_id, valid, affine)
                pose = replace_pose_intrinsics(pose, K, h, w, principal_canvas=(principal_canvas
                    if self.config.principal_point_mode == "crop_original" else None))
            if self.depth_refiner is not None:
                geometry["coarse_depth"] = geometry["depth"]
                patch_grid = (h // p, w // p)
                geometry["depth"] = self.depth_refiner(
                    images, geometry["depth"], geometry["depth_conf"],
                    K, c2w, valid, features[-1][0].float(), patch_grid,
                )
            base = unproject_depth(geometry["depth"], K, c2w)
            base = torch.where(valid[..., None, None, None], base, torch.zeros_like(base))
        geometry.update(K=K, c2w=c2w, camera_encoding=pose, base_points=base)
        keep_images = (images if (self.trajectory_refiner is not None
                                  and self.config.refinement_version == "v2") else None)
        return EncodedScene(features, geometry, camera_id, time_idx, valid, (h, w), images=keep_images)

    def decode(self, scene, query_time_idx=None, source_obs_idx=None, return_visibility=True):
        """Decode dense source trajectories with the configured memory scope.

        All-observation memory is independent of the requested target subset.
        Target-time grouping is still used for time conditions and visibility.
        """
        meta = build_metadata(scene.camera_id, scene.time_idx, query_time_idx,
                              source_obs_idx, scene.observation_valid,
                              all_observed_times=self.trajectory_refiner is not None)
        d = self.config.embed_dim
        h, w = scene.image_size
        b, sources = meta.source_index.shape
        internal_count = meta.internal_times.shape[1]
        camera_count = meta.camera_values.shape[1]
        l = (h//self.config.patch_size)*(w//self.config.patch_size)
        patch_grid = (h//self.config.patch_size, w//self.config.patch_size)
        memories, grouped_features, pooled_times = [], [], []
        all_observations = self.config.decoder_memory == "all_observations"
        for tap_index, (patch, _, time) in enumerate(scene.features):
            global_patch = patch[..., d:]
            needs_visibility_features = return_visibility and tap_index == len(scene.features)-1
            if not all_observations or needs_visibility_features:
                grouped = gather_observations(global_patch, meta.memory_index)
                grouped = torch.where(meta.memory_valid[..., None, None], grouped, 0)
            if needs_visibility_features:
                grouped_features.append(grouped)
            memories.append(global_patch.reshape(b, -1, d) if all_observations
                            else grouped.reshape(b, internal_count, camera_count*l, d))
            tokens = gather_observations(time[..., d:], meta.memory_index)
            weights = meta.memory_valid[..., None].to(tokens.dtype)
            pooled_times.append((tokens*weights).sum(2)/weights.sum(2).clamp_min(1))
        if all_observations:
            memory_camera = scene.camera_id[..., None].expand(-1, -1, l).reshape(b, -1)
            memory_valid = scene.observation_valid[..., None].expand(-1, -1, l).reshape(b, -1)
        else:
            memory_camera = meta.camera_values[:, None, :, None].expand(
                b, internal_count, camera_count, l).reshape(b, internal_count, camera_count*l)
            memory_valid = meta.memory_valid[..., None].expand(
                b, internal_count, camera_count, l).reshape(b, internal_count, camera_count*l)
        origin = self._time_origin(scene.time_idx, scene.observation_valid)
        target_pe = self.target_projection(self.frame_embedding(meta.internal_times-origin))
        need_surface_edges = (
            (self.refinement_active and self.config.refinement_version == "v2")
            or (return_visibility and self.config.visibility_edge_aware)
            or self.config.motion_spatial_adaln
        )
        obs_edge, obs_jump = None, None
        if need_surface_edges:
            from .edges import compute_depth_normal_edge
            obs_edge, obs_jump = compute_depth_normal_edge(
                scene.geometry["base_points"], scene.geometry["c2w"], scene.geometry["depth"]
            )

        spatial_geom_all = None
        if self.config.motion_spatial_adaln:
            with torch.no_grad():
                from torch.nn import functional as F
                s_obs = scene.geometry["depth"].shape[1]
                z_det = scene.geometry["depth"].detach().float().clamp_min(1e-4)
                z_med = []
                for bi in range(b):
                    zv = z_det[bi, scene.observation_valid[bi]]
                    zv = zv[torch.isfinite(zv) & (zv > 0)]
                    z_med.append(zv.median().clamp_min(1e-4) if zv.numel() else z_det.new_tensor(1.0))
                z_scale = torch.stack(z_med)[:, None, None, None]
                lz = (z_det / z_scale).log().clamp(-5.0, 5.0)
                bp_n = (scene.geometry["base_points"].detach().float() / z_scale[..., None])
                bp_n = (bp_n.sign() * torch.log1p(bp_n.abs())).clamp(-5.0, 5.0)
                cf_n = scene.geometry["depth_conf"].detach().float().clamp(1.0, 1e4).log()
                geom_hw = torch.cat((
                    lz[..., None],
                    bp_n,
                    obs_edge[..., None].float(),
                    torch.log1p(obs_jump[..., None].clamp(0.0, 10.0)),
                    cf_n[..., None],
                ), dim=-1)  # [B, S, H, W, 7]
                geom_nchw = geom_hw.reshape(b * s_obs, h, w, 7).permute(0, 3, 1, 2)
                geom_pool = F.avg_pool2d(geom_nchw, kernel_size=self.config.patch_size, stride=self.config.patch_size)
                spatial_geom_all = geom_pool.flatten(2).transpose(1, 2).reshape(b, s_obs, l, 7)

        target_base, target_edge, target_jump = None, None, None
        if return_visibility or self.refinement_active:
            target_depth = gather_observations(scene.geometry["depth"], meta.memory_index)
            target_conf = gather_observations(scene.geometry["depth_conf"], meta.memory_index)
            target_K = gather_observations(scene.geometry["K"], meta.memory_index)
            target_c2w = gather_observations(scene.geometry["c2w"], meta.memory_index)
            if self.refinement_active and self.config.refinement_version == "v2":
                target_base = gather_observations(scene.geometry["base_points"], meta.memory_index)
            if obs_edge is not None:
                target_edge = gather_observations(obs_edge, meta.memory_index)
                target_jump = gather_observations(obs_jump, meta.memory_index)
        prepared, target_prepared, refinement_scale = None, None, None
        target_pyramid, visibility_prepared = None, None
        # Bound additional live activations on long/native-resolution clips.
        # Estimate both K and V as FP32 even under AMP. Falling back changes
        # execution only, with the same weights, full queries and supervision.
        kv_bytes = sum(memory.numel() * 8 * self.config.motion_depth for memory in memories)
        use_kv_cache = (self.config.reuse_decoder_kv and sources > 1
                        and kv_bytes <= self.config.decoder_kv_cache_limit_mb * 2**20)
        prepared_memories = ([self.motion_decoder.prepare_memory(memory, patch_grid) for memory in memories]
                             if use_kv_cache else [None] * len(memories))
        if self.refinement_active:
            with torch.autocast(device_type=scene.camera_id.device.type, enabled=False):
                if self.config.refinement_version == "v2":
                    prepared = self.trajectory_refiner.prepare(
                        scene.features[-1][0], patch_grid, images=scene.images
                    )
                else:
                    prepared = self.trajectory_refiner.prepare(scene.features[-1][0], patch_grid)
                target_prepared = gather_observations(prepared, meta.memory_index)
                refinement_scale = self.trajectory_refiner.scene_scale(
                    scene.geometry["depth"], scene.observation_valid)
                if self.config.reuse_shared_computation and self.config.refinement_matching:
                    target_pyramid = self.trajectory_refiner.prepare_pyramid(target_prepared)
        if return_visibility and self.config.reuse_shared_computation:
            with torch.autocast(device_type=scene.camera_id.device.type, enabled=False):
                visibility_prepared = self.visibility_head.prepare_targets(grouped_features[-1].float(), patch_grid)
        trajectories, displacements, confidences = [], [], []
        coarse_trajectories, iteration_trajectories = [], []
        visibilities, visibility_logits, projection_valids = [], [], []
        refinement_updates, refinement_matches = [], []
        matching_logits, matching_centres, matching_support = [], [], []
        matching_offsets_uv = None
        matching_patch_grid = None
        matching_grid_stride = None

        def render_source(tap0, tap1, tap2, tap3, base, anchor_slot, source_valid,
                          source_feature, source_camera):
            # Checkpoint the complete dense head, including visibility. Its
            # full-resolution feature tensor is an intermediate, not a saved
            # output. Whole images/times are still computed together.
            with torch.autocast(device_type=scene.camera_id.device.type, enabled=False):
                motion = self.track_head([tap0, tap1, tap2, tap3], output_hw=(h, w))
                raw = motion["displacement"]
                anchor = gather_observations(raw, anchor_slot)
                delta_coarse = raw - anchor[:, None]
                xyz_coarse = base[:, None] + delta_coarse
                delta, xyz = delta_coarse, xyz_coarse
                refinement = None
                if self.refinement_active:
                    if self.config.refinement_version == "v2":
                        refinement = self.trajectory_refiner(
                            xyz_coarse, motion["features"], source_feature, target_prepared,
                            target_depth, target_conf, target_K, target_c2w, meta.memory_valid,
                            source_camera[:, None] == meta.camera_values,
                            meta.internal_times, meta.internal_valid, anchor_slot, refinement_scale,
                            target_pyramid, target_base=target_base,
                            target_edge=target_edge, target_jump=target_jump)
                    else:
                        refinement = self.trajectory_refiner(
                            xyz_coarse, motion["features"], source_feature, target_prepared,
                            target_depth, target_conf, target_K, target_c2w, meta.memory_valid,
                            source_camera[:, None] == meta.camera_values,
                            meta.internal_times, meta.internal_valid, anchor_slot, refinement_scale, target_pyramid)
                    delta = delta_coarse + refinement["correction"]
                    xyz = base[:, None] + delta
                delta = torch.where(source_valid[:, None, None, None, None], delta, 0)
                xyz = torch.where(source_valid[:, None, None, None, None], xyz, 0)
                confidence = torch.where(source_valid[:, None, None, None], motion["confidence"], 0)
                result = dict(trajectory=xyz, displacement=delta, confidence=confidence)
                if self.return_coarse_trajectory:
                    result["coarse_trajectory"] = torch.where(
                        source_valid[:, None, None, None, None], xyz_coarse, 0
                    )
                if refinement is not None:
                    result.update(refinement_update=refinement["correction_relative_norm"],
                                  refinement_match_fraction=refinement["match_fraction"])
                    if "iteration_corrections" in refinement:
                        iter_xyz = xyz_coarse[:, None] + refinement["iteration_corrections"]
                        result["iteration_trajectories"] = torch.where(
                            source_valid[:, None, None, None, None, None], iter_xyz, 0
                        )
                    if "matching_logits" in refinement:
                        result.update(
                            matching_logits=refinement["matching_logits"],
                            matching_center_uv=refinement["matching_center_uv"],
                            matching_support=refinement["matching_support"],
                        )
                if return_visibility:
                    vis = self.visibility_head(
                        trajectory=xyz, motion_features=motion["features"],
                        target_features=grouped_features[-1].float(),
                        target_depth=target_depth, target_depth_conf=target_conf,
                        target_K=target_K, target_c2w=target_c2w,
                        target_valid=meta.memory_valid, patch_grid=patch_grid,
                        prepared_targets=visibility_prepared,
                        target_edge=target_edge, target_jump=target_jump)
                    active = source_valid[:, None, None, None, None]
                    result.update(visibility=vis["visibility"]*active,
                                  visibility_logits=vis["visibility_logits"],
                                  projection_valid=vis["projection_valid"] & active)
                return result

        for source_slot in range(sources):
            source_index = meta.source_index[:, source_slot]
            source_time = meta.source_times[:, source_slot]
            source_camera = gather_observations(scene.camera_id, source_index)
            relative = meta.internal_times-source_time[:, None]
            delta_pe = self.delta_projection(self.frame_embedding(relative))
            source_geom = (gather_observations(spatial_geom_all, source_index)
                           if spatial_geom_all is not None else None)
            decoded = []
            for m, (patch, _, _) in enumerate(scene.features):
                src = gather_observations(patch[..., d:], source_index)
                condition = pooled_times[m]+target_pe+delta_pe
                decoded.append(self.motion_decoder(src, memories[m], condition,
                                source_camera, memory_camera, memory_valid, patch_grid,
                                prepared_memories[m], spatial_geom=source_geom))
            base = gather_observations(scene.geometry["base_points"], source_index)
            source_feature = (gather_observations(prepared, source_index) if prepared is not None
                              else base.new_empty(0))
            args = (*[x.float() for x in decoded], base, meta.source_slot[:, source_slot],
                    meta.source_valid[:, source_slot], source_feature, source_camera)
            rendered = (checkpoint(render_source, *args, use_reentrant=False)
                        if self.config.gradient_checkpointing and torch.is_grad_enabled()
                        else render_source(*args))
            if self.refinement_active:
                refinement_updates.append(rendered["refinement_update"])
                refinement_matches.append(rendered["refinement_match_fraction"])
                if "iteration_trajectories" in rendered:
                    it_traj = rendered["iteration_trajectories"]  # [B, K-1, U, H, W, 3]
                    # Gather requested target slots along U axis (dim=2).
                    idx_t = meta.target_slot[:, None, :, None, None, None].expand(
                        b, it_traj.shape[1], meta.target_slot.shape[1], h, w, 3
                    )
                    iteration_trajectories.append(it_traj.gather(2, idx_t))
                if "matching_logits" in rendered:
                    matching_logits.append(gather_observations(rendered["matching_logits"], meta.target_slot))
                    matching_centres.append(gather_observations(rendered["matching_center_uv"], meta.target_slot))
                    matching_support.append(gather_observations(rendered["matching_support"], meta.target_slot))
                    if matching_offsets_uv is None:
                        grid_hw = prepared.shape[-2:]
                        matching_patch_grid = tuple(grid_hw)
                        if self.config.refinement_version == "v2":
                            st = self.trajectory_refiner.stride
                            matching_offsets_uv = self.trajectory_refiner.offsets.to(base.device) * float(st)
                            matching_grid_stride = (st, st)
                        else:
                            matching_offsets_uv = self.trajectory_refiner.offsets.to(base.device) * base.new_tensor(
                                (w / grid_hw[1], h / grid_hw[0])
                            )
            if "coarse_trajectory" in rendered:
                coarse_trajectories.append(gather_observations(rendered["coarse_trajectory"], meta.target_slot))
            if return_visibility:
                visibilities.append(gather_observations(rendered["visibility"], meta.target_slot))
                visibility_logits.append(gather_observations(rendered["visibility_logits"], meta.target_slot))
                projection_valids.append(gather_observations(rendered["projection_valid"], meta.target_slot))
            trajectories.append(gather_observations(rendered["trajectory"], meta.target_slot))
            displacements.append(gather_observations(rendered["displacement"], meta.target_slot))
            confidences.append(gather_observations(rendered["confidence"], meta.target_slot))
        output = dict(scene.geometry)
        output.update(trajectory=torch.stack(trajectories, 1),
                      displacement=torch.stack(displacements, 1),
                      motion_confidence=torch.stack(confidences, 1),
                      source_obs_idx=meta.source_index, source_valid=meta.source_valid,
                      source_time_idx=meta.source_times, query_time_idx=meta.query_times,
                      camera_id=scene.camera_id, time_idx=scene.time_idx,
                      observation_valid=scene.observation_valid,
                      output_camera_id=meta.camera_values, output_camera_valid=meta.camera_valid,
                      target_observation_valid=gather_observations(meta.memory_valid, meta.target_slot))
        if coarse_trajectories:
            output["coarse_trajectory"] = torch.stack(coarse_trajectories, 1)
        if iteration_trajectories:
            output["refinement_iterations"] = torch.stack(iteration_trajectories, 1)
        if matching_logits:
            output.update(
                matching_logits=torch.stack(matching_logits, 1),
                matching_center_uv=torch.stack(matching_centres, 1),
                matching_support=torch.stack(matching_support, 1),
                matching_offsets_uv=matching_offsets_uv,
                matching_patch_grid=matching_patch_grid,
            )
            if matching_grid_stride is not None:
                output["matching_grid_stride"] = matching_grid_stride
        if return_visibility:
            output.update(visibility=torch.stack(visibilities, 1),
                          visibility_logits=torch.stack(visibility_logits, 1),
                          projection_valid=torch.stack(projection_valids, 1))
        if self.refinement_active:
            output.update(refinement_update=torch.stack(refinement_updates, 1),
                          refinement_match_fraction=torch.stack(refinement_matches, 1))
        return output

    def forward(self, images, camera_id, time_idx, query_time_idx=None,
                source_obs_idx=None, observation_valid=None, return_visibility=True, *, principal_canvas=None):
        return self.decode(self.encode(images, camera_id, time_idx, observation_valid,
                                       principal_canvas=principal_canvas),
                           query_time_idx, source_obs_idx, return_visibility)

    def load_4rc_weights(self, checkpoint, strict_base=True):
        from .checkpoint import load_4rc_weights
        return load_4rc_weights(self, checkpoint, strict_base=strict_base)

    @classmethod
    def from_checkpoint(cls, checkpoint, config=None, strict_base=True):
        from .checkpoint import config_from_checkpoint, read_checkpoint
        data = read_checkpoint(checkpoint)
        if config is None:
            config = config_from_checkpoint(data)
        model = cls(config)
        model.load_4rc_weights(data, strict_base=strict_base)
        return model
