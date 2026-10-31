"""CPU tests for the labels rendered into the views (loaders/pipelines/render_labels.py, r5). Importing loaders loads
the nuScenes tables (loaders/pipelines/loading.py), so this takes about a minute. Run from the repo root:
pytest -q tests/test_render_labels.py
"""
import numpy as np

from loaders.pipelines.render_labels import RenderOccLabels2D

PED, ROAD, MANMADE, VEG, FREE = 7, 11, 15, 16, 17


def results(mask_near=True):
    """One camera at the origin looking along +x (focal 4 px, 8 x 8 image), 1 m voxels on an 8 x 8 x 2 grid from
    (-4, -4, -1): a pedestrian voxel at x 2-3 m, a road voxel right behind it at x 3-4 m, a manmade voxel to the
    right (y -3 to -2 m) and a vegetation voxel behind the camera."""
    sem = np.full((8, 8, 2), FREE, np.uint8)
    sem[6, 4, 1], sem[7, 4, 1], sem[7, 1, 1], sem[1, 4, 1] = PED, ROAD, MANMADE, VEG
    mask = np.ones_like(sem, bool)
    mask[6, 4, 1] = mask_near
    ego2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
    K = np.array([[4, 0, 4, 0], [0, 4, 4, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    return dict(voxel_semantics=[sem], mask_camera=[mask], lidar2img=[K @ ego2cam], ego2lidar=np.eye(4),
                img_shape=[(8, 8, 3)])


def render(**kw):
    return RenderOccLabels2D(num_views=1, stride=1, pc_range=(-4, -4, -1, 4, 4, 1), voxel_size=1.0)(results(**kw))


def test_each_cell_shows_the_nearest_voxel_on_its_ray():
    seg = render()['gt_seg_2d']
    assert seg.shape == (1, 8, 8) and seg.dtype == np.uint8
    assert (seg[0, 2:4, 2:4] == PED).all()            # the pedestrian covers cells 2-3 and hides the road behind it
    assert (seg[0, 2:4, 6:8] == MANMADE).all()        # to the right: u 6 to 8
    assert not (seg == ROAD).any() and not (seg == VEG).any()   # hidden, and behind the camera
    assert seg[0, 0, 0] == 255 and seg[0, 5, 2] == 255          # no voxel seen there


def test_voxels_outside_the_camera_mask_are_not_drawn():
    seg = render(mask_near=False)['gt_seg_2d']
    assert (seg[0, 2:4, 3] == ROAD).all()             # the road voxel shows where the pedestrian was
    assert not (seg == PED).any()


def test_with_depth_each_cell_also_holds_its_nearest_voxels_depth():
    out = RenderOccLabels2D(num_views=1, stride=1, pc_range=(-4, -4, -1, 4, 4, 1), voxel_size=1.0,
                            with_depth=True)(results())
    seg, dep = out['gt_seg_2d'], out['gt_depth_2d']
    assert dep.shape == (1, 8, 8) and dep.dtype == np.float32
    assert np.allclose(dep[0, 2:4, 2:4], 2.5)          # the pedestrian voxel's centre, 2.5 m along the camera axis
    assert np.allclose(dep[0, 2:4, 6:8], 3.5)          # the manmade voxel at x 3-4 m
    assert (dep[seg == 255] == 0).all() and (dep[seg != 255] > 0).all()
