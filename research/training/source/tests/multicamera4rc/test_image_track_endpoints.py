from types import SimpleNamespace

import numpy as np
import torch

from multicamera4rc.datasets.image_tracks import attach_image_tracks, sparse_clip_endpoints


def test_resize_rejects_off_grid_endpoints_without_snapping_to_border():
    clip = SimpleNamespace(images=[np.zeros((8, 8, 3), np.uint8)] * 2, metadata={})
    sample = {"images": torch.zeros(2, 3, 4, 4), "targets": {}}
    sources = np.array([[0., 2.], [2., 2.], [3., 4.]])
    targets = np.array([[3., 3.], [7., 3.], [5., 4.]])
    attach_image_tracks(clip, sample, [(0, 1, sources, targets)], 10, (4, 4), "fit")
    torch.testing.assert_close(sample["targets"]["image_track_queries"], torch.tensor([[0., 1.25, 1.75]]))
    torch.testing.assert_close(sample["targets"]["image_track_uv"], torch.tensor([[2.25, 1.75]]))


def test_native_image_tracks_exclude_padding_at_both_ends():
    clip = SimpleNamespace(images=[np.zeros((8, 8, 3), np.uint8)] * 2,
                           metadata={"valid_image_y_bounds": [2, 6]})
    sample = {"images": torch.zeros(2, 3, 28, 28), "targets": {}}
    sources = np.array([[2., 1.], [2., 2.], [3., 5.]])
    targets = np.array([[3., 3.], [3., 6.], [5., 2.]])
    attach_image_tracks(clip, sample, [(0, 1, sources, targets)], 10, None, "native")
    torch.testing.assert_close(sample["targets"]["image_track_queries"], torch.tensor([[0., 3., 5.]]))
    torch.testing.assert_close(sample["targets"]["image_track_uv"], torch.tensor([[5., 2.]]))


def test_native_visibility_falls_back_to_annotation_validity_only_when_unspecified():
    uv = np.array([[[3., 2.], [4., 5.]], [[3., 4.], [5., 5.]]])
    clip = SimpleNamespace(images=[None] * 2, metadata={}, trajs_2d=uv,
                           visibs=np.ones((2, 2), dtype=bool),
                           valids=np.array([[True, True], [False, True]]), visibility_valids=None)
    pairs = sparse_clip_endpoints(clip, 10, native=True)
    assert len(pairs) == 2
    for source, target, src, dst in pairs:
        np.testing.assert_array_equal(src, uv[source, 1:])
        np.testing.assert_array_equal(dst, uv[target, 1:])
    clip.visibility_valids = np.ones((2, 2), dtype=bool)
    pairs = sparse_clip_endpoints(clip, 10, native=True)
    for source, target, src, dst in pairs:
        np.testing.assert_array_equal(src, uv[source])
        np.testing.assert_array_equal(dst, uv[target])
