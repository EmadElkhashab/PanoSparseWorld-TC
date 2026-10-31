"""2D targets for the refiner's image head (VoxelRefiner image_head, 29 Oct; docs/panoptic_plan.md, r5): the
current frame's labels rendered into its views, so the head learns what each image cell shows (the first surface
on its ray) rather than serving every voxel on the ray, as the 3D loss alone makes it. With depth (31 Oct, r6) also
how far that surface is, for the depth head (VoxelRefiner depth_bins)."""
import numpy as np
from mmdet.datasets.builder import PIPELINES

CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float32)  # [8, 3]


def render_labels(idx, cls, occ2img, img_hw, stride=4, pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                  voxel_size=0.4, max_cells=24, ignore=255, with_depth=False):
    """Voxels idx [P, 3] (grid indices) of classes cls [P] rendered into V views by occ2img [V, 4, 4] (voxel-grid
    frame to image pixels) at 1 / stride of the image size img_hw (H, W): [V, H // stride, W // stride] uint8.
    A voxel covers the cells its projected corners span (at most max_cells across, around its centre, near the
    camera); each cell shows the class of the nearest voxel covering it (depth of the centre), ignore where none
    does. Voxels with a corner less than 0.1 m in front of a camera are left out of that view. with_depth: also
    that voxel's centre depth per cell (metres along the camera axis, 0 where none), float32, as a second output."""
    V = len(occ2img)
    h, w = int(img_hw[0]) // stride, int(img_hw[1]) // stride
    out = np.full((V, h, w), ignore, np.uint8)
    dep = np.zeros((V, h, w), np.float32)
    if len(idx) == 0:
        return (out, dep) if with_depth else out
    lo = np.asarray(pc_range[:3], np.float32)
    corners = lo + (idx[:, None, :].astype(np.float32) + CORNERS) * voxel_size                  # [P, 8, 3]
    centres = lo + (idx.astype(np.float32) + 0.5) * voxel_size                                  # [P, 3]
    M = np.asarray(occ2img, np.float32)
    cam = np.einsum('vij,pkj->vpki', M[:, :3, :3], corners) + M[:, None, None, :3, 3]           # [V, P, 8, 3]
    depth = centres @ M[:, 2, :3].T + M[:, 2, 3]                                                 # [P, V]
    front = (cam[..., 2] > 0.1).all(-1)                                                           # [V, P]
    uv = cam[..., :2] / np.where(front[..., None], cam[..., 2], 1.0)[..., None] / stride        # [V, P, 8, 2], cells
    first = np.floor(uv.min(2)).astype(np.int64)                                                 # [V, P, 2]
    last = np.maximum(first, np.ceil(uv.max(2)).astype(np.int64) - 1)                            # cells, inclusive
    mid = (first + last) // 2
    first = np.maximum(np.maximum(first, mid - max_cells // 2), 0)
    last = np.minimum(np.minimum(last, mid + max_cells // 2), [w - 1, h - 1])
    v_i, p_i = np.nonzero(front & (first <= last).all(-1))
    if len(v_i) == 0:
        return (out, dep) if with_depth else out
    u0, v0 = first[v_i, p_i, 0], first[v_i, p_i, 1]
    cw = last[v_i, p_i, 0] - u0 + 1
    area = cw * (last[v_i, p_i, 1] - v0 + 1)
    rep = np.repeat(np.arange(len(v_i)), area)                                                   # one row per cell
    off = np.arange(len(rep)) - np.repeat(np.cumsum(area) - area, area)
    pix = (v_i[rep] * h + v0[rep] + off // cw[rep]) * w + u0[rep] + off % cw[rep]
    order = np.lexsort((depth[p_i, v_i][rep], pix))                                              # by cell, nearest first
    keep = np.ones(len(order), bool)
    keep[1:] = pix[order[1:]] != pix[order[:-1]]
    win = order[keep]
    out.reshape(-1)[pix[win]] = cls[p_i[rep[win]]]
    if not with_depth:
        return out
    dep.reshape(-1)[pix[win]] = depth[p_i[rep[win]], v_i[rep[win]]]
    return out, dep


@PIPELINES.register_module()
class RenderOccLabels2D:
    """gt_seg_2d [num_views, H / stride, W / stride]: the current frame's camera-visible labelled voxels
    (voxel_semantics[0] where mask_camera[0], free left out) rendered into its first num_views views (render_labels).
    with_depth (r6): also gt_depth_2d, the same voxels' centre depths per cell (0 where none). After
    RandomTransformImage, whose augmentation lidar2img includes, and LoadOccFromFile."""

    def __init__(self, num_views=6, stride=4, pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4), voxel_size=0.4,
                 free_class=17, max_cells=24, with_depth=False):
        self.num_views, self.stride, self.pc_range = num_views, stride, pc_range
        self.voxel_size, self.free_class, self.max_cells = voxel_size, free_class, max_cells
        self.with_depth = with_depth

    def __call__(self, results):
        sem, mask = np.asarray(results['voxel_semantics'][0]), np.asarray(results['mask_camera'][0], bool)
        idx = np.argwhere(mask & (sem != self.free_class))
        occ2img = np.asarray(results['lidar2img'][:self.num_views], np.float64) @ np.asarray(results['ego2lidar'])
        out = render_labels(idx, sem[tuple(idx.T)], occ2img, results['img_shape'][0][:2], self.stride, self.pc_range,
                            self.voxel_size, self.max_cells, with_depth=self.with_depth)
        if self.with_depth:
            results['gt_seg_2d'], results['gt_depth_2d'] = out
        else:
            results['gt_seg_2d'] = out
        return results
