"""Build disjoint Panoptic RGB track packs using a local CoTracker checkpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from .adapters.base import InvalidClipError
from .adapters.panoptic import PanopticAdapter, heldout_sequence_reason


def _write_json(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


@torch.inference_mode()
def _camera_tracks(model, images, support, frames, device):
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
    difference = np.maximum.reduce([cv2.absdiff(gray[0], gray[t]) for t in frames[1:]])
    motion_roi = cv2.dilate((difference > 12).astype(np.uint8), np.ones((7, 7), np.uint8))
    roi = (support[0] & (motion_roi != 0)).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(gray[0], 192, 0.005, 6, mask=roi)
    if corners is None:
        return None
    source = corners[:, 0].astype(np.float32)
    video = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)[None].float()
    queries = torch.from_numpy(np.column_stack((np.zeros(len(source), np.float32), source))).to(device)[None]
    forward, seen = model(video, queries=queries)
    uv = forward[0, frames].float().cpu().numpy()
    visible = seen[0, frames].bool().cpu().numpy()
    h, w = gray[0].shape
    visible &= np.isfinite(uv).all(-1) & ((uv >= 0) & (uv <= (w-1, h-1))).all(-1)
    for index, t in enumerate(frames):
        x, y = np.rint(np.where(visible[index, :, None], uv[index], 0)).astype(np.int64).T
        visible[index] &= support[t][y, x]
    for index, t in enumerate(frames[1:], 1):
        candidates = np.flatnonzero(visible[index] & visible[0])
        if not len(candidates):
            continue
        backward_queries = torch.from_numpy(np.column_stack((
            np.zeros(len(candidates), np.float32), uv[index, candidates]))).to(device)[None]
        reverse, reverse_seen = model(video[:, :t+1].flip(1), queries=backward_queries)
        endpoint = reverse[0, -1].float().cpu().numpy()
        reverse_error = np.linalg.norm(endpoint - source[candidates], axis=-1)
        certified = reverse_seen[0, -1].bool().cpu().numpy() & (reverse_error <= 2)
        if t <= 4:
            # A second RGB estimator checks short edges independently.
            lk, status, _ = cv2.calcOpticalFlowPyrLK(gray[0], gray[t], source[candidates, None], None)
            if lk is None:
                certified[:] = False
            else:
                certified &= (status[:, 0].astype(bool)
                              & (np.linalg.norm(lk[:, 0] - uv[index, candidates], axis=-1) <= 2))
        visible[index, candidates] &= certified
    displacement = np.linalg.norm(uv - source[None], axis=-1)
    moving = np.where(visible, displacement, 0).max(0) >= 3
    keep = moving & visible[0] & visible[1:].any(0)
    if not keep.any():
        return None
    visible = visible[:, keep]
    return np.where(visible[..., None], uv[:, keep], 0), visible


def make_packs(args):
    from cotracker.predictor import CoTrackerPredictor

    cfg = json.loads(args.data_config.read_text())
    geom = next(s for s in cfg['sources'] if s['name'] == 'panoptic_calibration_kinoptic_geometry')
    human = json.loads(args.human_manifest.read_text())
    geometry_root = Path(geom['root'])
    aliases = geom['options'].get('sequence_aliases', {})
    whitelist = set(human['inherited_scene_whitelist'])
    eligible = {}
    for row in human['samples']:
        scene = row['scene']
        if (row['split'] == 'train' and scene in whitelist and (geometry_root / scene).is_dir()
                and not heldout_sequence_reason(scene, aliases)):
            eligible.setdefault(scene, []).append(row['source_frame'])
    rng = random.Random(args.seed)
    scenes = sorted(eligible)
    rng.shuffle(scenes)
    scenes = scenes[:args.captures]
    raw = args.output / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        link = raw / scene
        if not link.is_symlink():
            link.symlink_to(geometry_root / scene, target_is_directory=True)
        if link.resolve() != (geometry_root / scene).resolve():
            raise ValueError(f'incorrect source for {scene}')
    adapter = PanopticAdapter(raw, max_long_side=args.long_side, min_cameras=2, strict=True,
                              index_workers=4, cache_dir=args.output / 'cache', sequence_aliases=aliases)
    model = CoTrackerPredictor(checkpoint=str(args.checkpoint)).to(args.device).eval()
    offsets = [0, 1, 2, 4, 8, 16]
    rows, skipped = [], []
    for ordinal, scene in enumerate(scenes):
        starts = sorted(set(eligible[scene]))
        rng.shuffle(starts)
        successes = 0
        for start in starts:
            if start + offsets[-1] >= adapter.get_num_frames(scene):
                continue
            physical = list(range(start, start + offsets[-1] + 1))
            try:
                clip = adapter.load_clip(scene, physical * 2, layout_num_cameras=2,
                                         layout_num_times=len(physical), sampling_seed=args.seed + ordinal)
            except (InvalidClipError, OSError) as error:
                skipped.append(dict(scene=scene, frame=start, reason=str(error)[:300]))
                continue
            n, t = len(physical), len(offsets)
            tracks = [_camera_tracks(model, clip.images[i*n:(i+1)*n],
                                     clip.metadata['pixel_support'][i*n:(i+1)*n], offsets, args.device)
                      for i in range(2)]
            if any(track is None for track in tracks):
                skipped.append(dict(scene=scene, frame=start, reason='no track in at least one camera'))
                continue
            if any(v[1:4].sum() < 12 or v[4:].sum() < 12 for _, v in tracks):
                skipped.append(dict(scene=scene, frame=start, reason='insufficient short or long support'))
                continue
            count = sum(uv.shape[1] for uv, _ in tracks)
            uv = np.zeros((2*t, count, 2), dtype=np.float32)
            visible = np.zeros((2*t, count), dtype=bool)
            first = 0
            for i, (camera_uv, camera_visible) in enumerate(tracks):
                last = first + camera_uv.shape[1]
                uv[i*t:(i+1)*t, first:last] = camera_uv
                visible[i*t:(i+1)*t, first:last] = camera_visible
                first = last
            keep = [i*n + frame for i in range(2) for frame in offsets]
            case = f'{scene}_{start:08d}'
            path = args.output / f'{case}.npz'
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, images=np.stack(clip.images)[keep], K=clip.intrinsics[keep],
                                E=clip.extrinsics[keep], pixel_support=np.stack(clip.metadata['pixel_support'])[keep],
                                track_uv=uv, track_visible=visible)
            tmp.replace(path)
            rows.append(dict(case=case, scene=scene, path=path.name, label_source='rgb_cycle_checked_pseudo',
                             sha256=sha256(path.read_bytes()).hexdigest(), frames=[physical[i] for i in offsets],
                             cameras=[clip.metadata['camera_names'][0], clip.metadata['camera_names'][n]],
                             short_points=sum(int(v[1:4].sum()) for _, v in tracks),
                             long_points=sum(int(v[4:].sum()) for _, v in tracks)))
            print(json.dumps(rows[-1]), flush=True)
            successes += 1
            if successes >= args.windows_per_capture:
                break
    manifest = dict(kind='mvmc_panoptic_rgb_tracks_v1', split='train',
                    training_captures=scenes, source_config_sha256=sha256(args.data_config.read_bytes()).hexdigest(),
                    human_manifest_sha256=sha256(args.human_manifest.read_bytes()).hexdigest(),
                    tracker_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(), samples=rows, skipped=skipped)
    _write_json(args.output / 'manifest.json', manifest)
    if len({row['scene'] for row in rows}) < args.captures:
        raise ValueError('some requested captures did not meet both short and long track admission')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-config', type=Path, required=True)
    parser.add_argument('--human-manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--captures', type=int, default=12)
    parser.add_argument('--windows-per-capture', type=int, default=2)
    parser.add_argument('--seed', type=int, default=72)
    parser.add_argument('--long-side', type=int, default=518)
    parser.add_argument('--device', default='cuda')
    cv2.setNumThreads(1)
    make_packs(parser.parse_args())
