"""Calibrated Panoptic RGB-only training windows with certified 2D pseudo tracks."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .base import BaseAdapter, UnifiedClip
from .panoptic import heldout_sequence_reason


class PanopticTracksAdapter(BaseAdapter):
    dataset_name = 'panoptic_tracks'

    def __init__(self, root, split='train', manifest='manifest.json', manifest_sha256=None):
        self.root = Path(root).resolve()
        path = self.root / manifest
        payload = path.read_bytes()
        if manifest_sha256 is not None and sha256(payload).hexdigest() != manifest_sha256:
            raise ValueError('Panoptic RGB track manifest changed')
        data = json.loads(payload)
        if split != 'train' or data.get('kind') != 'mvmc_panoptic_rgb_tracks_v1':
            raise ValueError('Panoptic RGB track packs must come from their disjoint training split')
        safe = set(data['training_captures'])
        self.records = {}
        for row in data['samples']:
            case, capture = row['case'], row['scene']
            pack = (self.root / row['path']).resolve()
            if (capture not in safe or heldout_sequence_reason(capture) or case in self.records
                    or not pack.is_relative_to(self.root) or row['label_source'] != 'rgb_cycle_checked_pseudo'):
                raise ValueError(f'invalid Panoptic RGB track admission for {case}')
            self.records[case] = dict(row, path=pack)
        if not self.records:
            raise ValueError('Panoptic RGB track manifest has no eligible cases')
        self.sequences = sorted(self.records)

    def __len__(self):
        return len(self.sequences)

    def list_sequences(self):
        return self.sequences.copy()

    def get_sequence_name(self, index):
        return self.sequences[index]

    def get_num_frames(self, sequence_name):
        return len(self.records[sequence_name]['frames'])

    def get_sequence_info(self, sequence_name):
        row = self.records[sequence_name]
        return dict(num_cameras=len(row['cameras']), physical_scene=row['scene'])

    def load_clip(self, sequence_name, frame_indices, *, layout_num_cameras,
                  layout_num_times, sampling_seed=0):
        row = self.records[sequence_name]
        c, t = len(row['cameras']), len(row['frames'])
        if (layout_num_cameras, layout_num_times) != (c, t) or list(frame_indices) != list(range(t)) * c:
            raise ValueError('Panoptic RGB track packs require their complete camera-major layout')
        payload = row['path'].read_bytes()
        if sha256(payload).hexdigest() != row['sha256']:
            raise ValueError(f'Panoptic RGB track pack changed: {sequence_name}')
        with np.load(BytesIO(payload), allow_pickle=False) as pack:
            images, k, e = pack['images'], pack['K'], pack['E']
            support = pack['pixel_support']
            pixels, visible = pack['track_uv'], pack['track_visible']
        if (images.ndim != 4 or images.shape[0] != c * t or images.shape[-1] != 3
                or images.dtype != np.uint8 or support.shape != images.shape[:-1]
                or k.shape != (c*t, 3, 3) or e.shape != (c*t, 4, 4)
                or visible.ndim != 2 or len(visible) != c * t or pixels.shape != (*visible.shape, 2)):
            raise ValueError(f'inconsistent Panoptic RGB track pack layout: {sequence_name}')
        return UnifiedClip(dataset_name=self.dataset_name, sequence_name=sequence_name,
                           frame_paths=[f"{row['path']}#{i}" for i in range(c*t)],
                           images=list(images), depths=None, normals=None, trajs_2d=None,
                           trajs_3d_world=None, valids=None, visibs=None, intrinsics=k, extrinsics=e,
                           metadata=dict(time_idx=row['frames']*c, slot_camera=np.repeat(np.arange(c), t),
                                         extrinsics_convention='w2c', pixel_coordinates='array_index_v1',
                                         camera_valid=np.ones(c*t, dtype=bool), pixel_support=support,
                                         image_track_pixels=pixels, image_track_visible=visible,
                                         supervision_kind='camera_only', has_depth=False, has_tracks=False,
                                         physical_scene=row['scene'], pseudo_is_true_gt=False))

    def sanity_check(self, sequence_name):
        info = self.get_sequence_info(sequence_name)
        t = self.get_num_frames(sequence_name)
        c = info['num_cameras']
        sample = self.load_clip(sequence_name, list(range(t))*c, layout_num_cameras=c, layout_num_times=t)
        return dict(info, observations=len(sample.images), visible_tracks=int(sample.metadata['image_track_visible'].sum()))
