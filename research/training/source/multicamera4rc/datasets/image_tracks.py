"""Direct image-plane correspondences, with validity independent of depth."""

import numpy as np
import torch


def _sample_indices(valid, limit):
    indices = np.flatnonzero(valid)
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return indices


def dense_endpoint(source, target, endpoint, valid, limit):
    """Make a small native-grid pair from a dense flow field."""
    indices = _sample_indices(valid, limit)
    y, x = np.unravel_index(indices, valid.shape)
    return source, target, np.stack((x, y), axis=-1), endpoint[y, x]


def sparse_endpoints(uv, visible, cameras, times, limit):
    """Retain both short and long same-camera edges of a persistent track."""
    pairs = []
    for source, time in enumerate(times):
        for target in np.flatnonzero((cameras == cameras[source]) & (times != time)):
            indices = _sample_indices(visible[source] & visible[target], limit)
            if len(indices):
                pairs.append((source, target, uv[source, indices], uv[target, indices]))
    return pairs


def attach_image_tracks(clip, sample, pairs, limit, image_size, image_mode):
    from .bridge import _content_size

    active = np.flatnonzero(clip.metadata.get("valid_slot", np.ones(len(clip.images), bool)))
    slots = {old: new for new, old in enumerate(active)}
    support = clip.metadata.get("pixel_support")
    canvas = tuple(sample["images"].shape[-2:])
    shift = -0.5 if clip.metadata.get("pixel_coordinates") in ("legacy_h5", "legacy_native") else 0.0

    def transform(uv, obs):
        height, width = clip.images[obs].shape[:2]
        size = np.array((width, height))
        uv = uv + shift
        valid = np.isfinite(uv).all(-1) & (uv >= 0).all(-1) & (uv <= size - 1).all(-1)
        bounds = clip.metadata.get("valid_image_y_bounds")
        if bounds is not None:
            valid &= (uv[:, 1] >= bounds[0]) & (uv[:, 1] < bounds[1])
        uv = np.where(valid[:, None], uv, 0)
        if support is not None:
            x, y = np.rint(uv).astype(np.int64).T
            valid &= np.asarray(support[obs], dtype=bool)[y, x]
        h, w = _content_size(height, width, image_size or canvas, image_mode)
        transformed = (uv + 0.5) * (np.array((w, h)) / size) - 0.5
        valid &= ((transformed >= 0) & (transformed <= (w - 1, h - 1))).all(-1)
        return transformed, valid

    queries, targets, endpoint_slots = [], [], []
    pair_budget = max(1, limit // max(1, len(pairs)))
    for source, target, source_uv, target_uv in pairs:
        if source not in slots or target not in slots:
            continue
        source_uv, valid_source = transform(source_uv, source)
        target_uv, valid_target = transform(target_uv, target)
        chosen = _sample_indices(valid_source & valid_target, pair_budget)
        queries.append(np.column_stack((np.full(len(chosen), slots[source]), source_uv[chosen])))
        targets.append(target_uv[chosen])
        endpoint_slots.append(np.full(len(chosen), slots[target], dtype=np.int64))
    query = np.concatenate(queries) if queries else np.empty((0, 3))
    uv = np.concatenate(targets) if targets else np.empty((0, 2))
    obs = np.concatenate(endpoint_slots) if endpoint_slots else np.empty(0, dtype=np.int64)
    keep = _sample_indices(np.ones(len(query), dtype=bool), limit)
    sample["targets"].update(image_track_queries=torch.from_numpy(query[keep].astype(np.float32)),
                             image_track_uv=torch.from_numpy(uv[keep].astype(np.float32)),
                             image_track_obs=torch.from_numpy(obs[keep]),
                             image_track_valid=torch.ones(len(keep), dtype=torch.bool))


def sparse_clip_endpoints(clip, limit, *, native=False):
    metadata = clip.metadata
    pixels = clip.trajs_2d if native else metadata.get("image_track_pixels")
    if pixels is None:
        return []
    if native:
        visible = np.asarray(clip.visibs, dtype=bool)
        known = clip.visibility_valids if clip.visibility_valids is not None else clip.valids
        if known is None or np.shape(known) != visible.shape:
            raise ValueError("native image tracks require visibility validity for each observation and track")
        visible = visible & np.asarray(known, dtype=bool)
    else:
        visible = np.asarray(metadata["image_track_visible"], dtype=bool)
    pixels = np.asarray(pixels)
    if pixels.shape != (*visible.shape, 2) or len(visible) != len(clip.images):
        raise ValueError("image track pixels and visibility must cover every observation")
    from .bridge import _frame_labels

    count = len(visible)
    cameras = np.asarray(metadata.get("slot_physical_camera_id", metadata.get("slot_camera", np.zeros(count))))
    times = _frame_labels(metadata, count, cameras)
    visible = visible & np.isfinite(pixels).all(-1)
    return sparse_endpoints(pixels, visible, cameras, times, limit)
