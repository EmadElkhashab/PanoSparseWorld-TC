"""Instance targets on the trunk's predicted points.

Each predicted point takes the instance ID of its nearest occupied GT voxel, the same
nearest-neighbour pairing SparseWorldHead uses for its class targets. Points farther than
`max_dist` from every occupied voxel have no target and are ignored by matching and losses.

field_targets (31 Oct): the BEV targets of the instance fields (InstanceFieldHead, design 2).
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


def gaussian_radius(height, width, min_overlap=0.1):
    """CenterNet's heatmap radius (cells) for objects of height x width cells [K]: the smallest of its three cases, so
    a box around any cell within it still overlaps the object's by min_overlap (Zhou et al. 2019; CenterPoint uses 0.1)."""
    a1, b1, c1 = 1, height + width, width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + torch.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (height + width), (1 - min_overlap) * width * height
    r2 = (b2 + torch.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (height + width), (min_overlap - 1) * width * height
    r3 = (b3 + torch.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return torch.minimum(torch.minimum(r1, r2), r3)


def field_targets(sem, inst, visible, pc_range, num_things=10, num_classes=18, min_radius=1, min_overlap=0.1):
    """BEV targets of one frame for the instance fields. sem, inst, visible (camera mask): [X, Y, Z]; pc_range: tensor
    (6,) on their device. Objects: thing voxels (classes 1..num_things) with an ID. Returns a dict:
      heat    [X, Y]: max over objects of a Gaussian (CenterNet radius from the footprint, at least min_radius cells)
              around the cell holding the object's centre, exactly 1 there;
      owner   [X, Y] long: per column the object (index into ids) with most camera-visible voxels in it, -1 none;
      seen    [X, Y] bool: columns with a camera-visible voxel;
      ids [K], centres [K, 3] (mean of all the object's voxels, metres), classes [K] (majority Occ3D class)."""
    X, Y, Z = sem.shape
    dev = sem.device
    size = (pc_range[3:] - pc_range[:3]) / torch.tensor([X, Y, Z], device=dev, dtype=pc_range.dtype)
    sem, inst, visible = sem.long(), inst.long(), visible.bool()
    thing = (sem >= 1) & (sem <= num_things) & (inst > 0)
    heat = torch.zeros(X, Y, device=dev)
    owner = torch.full((X * Y,), -1, dtype=torch.long, device=dev)
    seen = visible.any(-1)
    idx = thing.nonzero()
    if not len(idx):
        return dict(heat=heat, owner=owner.view(X, Y), seen=seen, ids=inst.new_zeros(0),
                    centres=pc_range.new_zeros(0, 3), classes=sem.new_zeros(0))
    ids, inv = inst[thing].unique(return_inverse=True)
    K = len(ids)
    count = torch.bincount(inv, minlength=K)
    xyz = pc_range[:3] + (idx.to(pc_range.dtype) + 0.5) * size
    centres = pc_range.new_zeros(K, 3).index_add_(0, inv, xyz) / count[:, None]
    classes = torch.bincount(inv * num_classes + sem[thing], minlength=K * num_classes).view(K, -1).argmax(1)
    lo = idx.new_full((K, 2), max(X, Y)).scatter_reduce_(0, inv[:, None].expand(-1, 2), idx[:, :2], 'amin')
    hi = idx.new_full((K, 2), -1).scatter_reduce_(0, inv[:, None].expand(-1, 2), idx[:, :2], 'amax')
    ext = (hi - lo + 1).float()
    radius = gaussian_radius(ext[:, 0], ext[:, 1], min_overlap).floor().clamp(min=min_radius)
    sigma = (2 * radius + 1) / 6
    cell = ((centres[:, :2] - pc_range[:2]) / size[:2]).floor().long()
    cell = torch.stack([cell[:, 0].clamp(0, X - 1), cell[:, 1].clamp(0, Y - 1)], 1)
    gx = torch.arange(X, device=dev, dtype=torch.float)[:, None]
    gy = torch.arange(Y, device=dev, dtype=torch.float)[None]
    for k0 in range(0, K, 64):  # [k, X, Y] at a time
        c, s = cell[k0:k0 + 64].float(), sigma[k0:k0 + 64]
        d2 = (gx[None] - c[:, 0, None, None]) ** 2 + (gy[None] - c[:, 1, None, None]) ** 2
        heat = torch.maximum(heat, torch.exp(-d2 / (2 * s[:, None, None] ** 2)).amax(0))
    heat[cell[:, 0], cell[:, 1]] = 1.0
    vis = visible[thing]
    if vis.any():
        col = idx[vis, 0] * Y + idx[vis, 1]
        keys, n = torch.unique(col * K + inv[vis], return_counts=True)
        c, k = torch.div(keys, K, rounding_mode='floor'), keys % K
        order = torch.argsort(c * (n.max() + 1) + n)                 # by column, then count
        c, k = c[order], k[order]
        last = torch.ones_like(c, dtype=torch.bool)                   # the largest count of each column
        last[:-1] = c[1:] != c[:-1]
        owner[c[last]] = k[last]
    return dict(heat=heat, owner=owner.view(X, Y), seen=seen, ids=ids, centres=centres, classes=classes)
