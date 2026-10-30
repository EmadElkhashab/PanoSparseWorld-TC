"""Instance targets on the trunk's predicted points.

Each predicted point takes the instance ID of its nearest occupied GT voxel, the same
nearest-neighbour pairing SparseWorldHead uses for its class targets. Points farther than
`max_dist` from every occupied voxel have no target and are ignored by matching and losses.
"""
import torch


def nearest_gt(points, gt_points):
    """Index of the nearest GT point for each point, and the distance to it.

    points [N, 3], gt_points [M, 3] (M > 0). Uses mmcv's kNN on the GPU, cdist on the CPU.
    """
    if points.is_cuda:
        from mmcv.ops import knn

        idx = knn(1, gt_points[None].float().contiguous(), points[None].float().contiguous())
        idx = idx.view(-1).long()
    else:
        idx = torch.cat([torch.cdist(chunk, gt_points).argmin(dim=1) for chunk in points.split(4096)])
    return idx, (points - gt_points[idx]).norm(dim=-1)


def occupied_voxels(sem, inst, pc_range, empty_label=17):
    """Centres [M, 3], classes [M] and instance IDs [M] of the occupied voxels of one frame.

    sem, inst: [X, Y, Z]; pc_range: tensor (6,) on the same device.
    """
    idx = (sem != empty_label).nonzero()
    size = (pc_range[3:] - pc_range[:3]) / torch.tensor(sem.shape, device=sem.device, dtype=pc_range.dtype)
    centres = pc_range[:3] + (idx.to(pc_range.dtype) + 0.5) * size
    return centres, sem[idx[:, 0], idx[:, 1], idx[:, 2]].long(), inst[idx[:, 0], idx[:, 1], idx[:, 2]].long()


def point_targets(points, sem, inst, pc_range, max_dist=0.6, empty_label=17):
    """Instance ID [N] (0 = none) and valid flag [N] for predicted points [N, 3] in metres,
    plus {instance ID: Occ3D class} and {instance ID: voxel centroid in metres} for the
    instances present in the frame."""
    centres, classes, ids = occupied_voxels(sem, inst, pc_range, empty_label)
    if len(centres) == 0:
        none = points.new_zeros(len(points), dtype=torch.long)
        return none, none.bool(), {}, {}
    idx, dist = nearest_gt(points, centres)
    has_id = ids > 0
    id_class = dict(zip(ids[has_id].tolist(), classes[has_id].tolist()))
    uniq, inverse = ids[has_id].unique(return_inverse=True)
    sums = centres.new_zeros(len(uniq), 3).index_add_(0, inverse, centres[has_id])
    counts = torch.bincount(inverse, minlength=len(uniq)).clamp(min=1)[:, None]
    id_centre = dict(zip(uniq.tolist(), (sums / counts).unbind(0)))
    return ids[idx], dist <= max_dist, id_class, id_centre
