"""Load original 4RC weights or native multi-camera training checkpoints."""

from collections.abc import Mapping
import os
from pathlib import Path

import torch

from .config import MultiCamera4RCConfig


def config_from_checkpoint(data, fallback=None):
    """Restore saved execution semantics, including checkpoints predating scopes.

    Historical native checkpoints used target-time memory and absolute frame
    encodings. New models use all observations and a shared clip time origin.
    Weight compatibility does not justify changing a resumed computation, so
    migration of either setting is explicit.
    """
    values = data.get("config") if isinstance(data, Mapping) else None
    if isinstance(values, Mapping) and "embed_dim" in values:
        values = dict(values)
        values.setdefault("decoder_memory", "target_time")
        values.setdefault("time_origin", "absolute")
        return MultiCamera4RCConfig.from_dict(values)
    return fallback if fallback is not None else MultiCamera4RCConfig()


def read_checkpoint(checkpoint, *, mmap=False):
    if isinstance(checkpoint, Mapping):
        return checkpoint
    path = Path(checkpoint)
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("install the 'weights' extra to read safetensors") from exc
        return load_file(str(path), device="cpu")
    if mmap:
        # Only the ZIP serialization supports mmap. Keep loading older .pth
        # files that were written with the legacy torch.save format.
        with path.open("rb") as stream:
            mmap = stream.read(4) == b"PK\x03\x04"
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def _is_extension_key(key):
    return (key.startswith(("backbone.frame_projection.", "target_projection.",
                            "delta_projection.", "visibility_head.", "cam_dec.fc_principal.",
                            "trajectory_refiner.", "depth_refiner.",
                            "motion_decoder.spatial_geom_encoder.",
                            "visibility_head.edge_cue_proj."))
            or key == "motion_decoder.camera_bias"
            or key.endswith(".attn.camera_relation_weight"))


def _is_tier2_upgrade_key(key):
    return key.startswith((
        "trajectory_refiner.",
        "depth_refiner.",
        "motion_decoder.spatial_geom_encoder.",
        "visibility_head.edge_cue_proj.",
    ))


def load_native_partial_weights(model, checkpoint):
    """Load a native checkpoint into a zero-initialized Tier 2 upgraded model.

    All non-upgrade parameters (backbone, DualDPT, cam_dec, motion_decoder core,
    track_head, visibility_head core, time projections) MUST match in name and
    shape.  Only Tier 2 extension/replacement keys (v2 refiner, depth_refiner,
    spatial_geom_encoder, visibility edge_cue_proj) may be newly initialized or
    replaced.  When crossing refinement versions (e.g., v1 -> v2), all
    ``trajectory_refiner.*`` weights are left freshly zero-initialized so
    step-0 predictions match ``coarse_trajectory`` exactly rather than mixing
    v1 heads onto v2 features.
    """
    data = read_checkpoint(checkpoint)
    if not isinstance(data, Mapping):
        raise ValueError("checkpoint must contain a state dictionary")
    raw_cfg = data.get("config") if isinstance(data.get("config"), Mapping) else {}
    src_ref_ver = raw_cfg.get("refinement_version", "v1")
    dst_ref_ver = getattr(model.config, "refinement_version", "v1")
    skip_refiner_version_mismatch = (src_ref_ver != dst_ref_ver)
    for wrapper in ("model", "state_dict", "model_state_dict"):
        if wrapper in data and isinstance(data[wrapper], Mapping):
            data = data[wrapper]
            break
    state = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        for prefix in ("module.", "_orig_mod.", "model."):
            while key.startswith(prefix):
                key = key[len(prefix):]
        state[key] = value
    expected = model.state_dict()
    matched, skipped_shape = {}, []
    for key, exp_tensor in expected.items():
        if key not in state:
            continue
        if skip_refiner_version_mismatch and key.startswith("trajectory_refiner."):
            skipped_shape.append((key, tuple(state[key].shape), tuple(exp_tensor.shape)))
            continue
        if state[key].shape == exp_tensor.shape:
            matched[key] = state[key]
        elif _is_tier2_upgrade_key(key):
            skipped_shape.append((key, tuple(state[key].shape), tuple(exp_tensor.shape)))
        else:
            raise ValueError(
                f"non-upgrade parameter shape mismatch: {key} {tuple(state[key].shape)} vs {tuple(exp_tensor.shape)}"
            )
    missing = sorted(set(expected) - set(matched))
    missing_core = [k for k in missing if not _is_tier2_upgrade_key(k)]
    unexpected = sorted(set(state) - set(matched) - {k for k, _, _ in skipped_shape})
    unexpected_core = [k for k in unexpected if not _is_tier2_upgrade_key(k)]
    if missing_core or unexpected_core:
        raise ValueError(
            f"native partial upgrade must match all core modules; "
            f"missing_core={missing_core}, unexpected_core={unexpected_core}"
        )
    model.load_state_dict(matched, strict=False)
    return dict(
        matched=len(matched),
        newly_initialized=missing,
        replaced_upgrade_keys=unexpected,
        skipped_shape_upgrade_keys=skipped_shape,
    )


def load_4rc_weights(model, checkpoint, strict_base=True):
    """Require original module coverage; only newly added parameters may be absent.

    A D4RT checkpoint is not a 4RC checkpoint. Shape mismatches always raise,
    including in partial mode; no incompatible weight is silently reshaped.
    """
    data = read_checkpoint(checkpoint)
    if not isinstance(data, Mapping):
        raise ValueError("checkpoint must contain a state dictionary")
    native = data.get("architecture") == "multicamera4rc"
    for wrapper in ("model", "state_dict", "model_state_dict"):
        if wrapper in data and isinstance(data[wrapper], Mapping):
            data = data[wrapper]
            break
    state = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "_orig_mod.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        if key in state:
            raise ValueError(f"duplicate checkpoint key after removing prefixes: {key}")
        state[key] = value
    expected = model.state_dict()
    matched = {key: value for key, value in state.items() if key in expected}
    if not matched:
        raise ValueError("no weights match this model; use 4RC weights, not existing D4RT weights")
    mismatches = {key: (tuple(value.shape), tuple(expected[key].shape))
                  for key, value in matched.items() if value.shape != expected[key].shape}
    if mismatches:
        raise ValueError(f"checkpoint architecture/shape mismatch: {mismatches}")
    missing = sorted(set(expected)-set(matched))
    missing_base = [key for key in missing if not _is_extension_key(key)]
    unexpected = sorted(set(state)-set(expected))
    if strict_base and native and (missing or unexpected):
        raise ValueError(f"native checkpoint must cover the complete model; missing={missing}, unexpected={unexpected}")
    if strict_base and missing_base:
        raise ValueError(f"checkpoint is missing original 4RC parameters: {missing_base}")
    # Validate the entire mapping before mutating any parameter.
    model.load_state_dict(matched, strict=False)
    return dict(matched=len(matched), missing=missing, missing_base=missing_base,
                unexpected=unexpected)


def save_checkpoint(path, model, optimizer=None, step=0, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(architecture="multicamera4rc", format_version=2,
                model=model.state_dict(), config=model.config.to_dict(), step=int(step),
                **metadata)
    if optimizer is not None:
        data["optimizer"] = optimizer.state_dict()
    temporary = path.with_name(path.name+".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def publish_checkpoint_alias(source, alias):
    """Publish a second name for a completed save without rewriting old paths.

    Called only after the final checkpoint is atomically saved. An existing
    numbered checkpoint may already be frozen by another job, so leave it
    intact even when it represents the same training step.
    """
    source, alias = Path(source), Path(alias)
    if source.is_symlink() or not source.is_file():
        raise ValueError("checkpoint alias source must be a completed regular file")
    try:
        os.link(source, alias)
    except FileExistsError:
        return False
    return True
