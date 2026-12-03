"""Instance fields on the refined forecast (design 2, SW-PanoField; docs/panoptic_plan.md, 31 Oct).

FIERY's recipe, where VPQ comes from, on the voxel refiner's dense BEV features instead of queries. Per forecast frame:
a centre heatmap, each column's offset to its object's centre, the objects' backward flow (where each was in the frame
before, which carries its ID), and a thing class per column. No matching: dense losses on the labels' objects, which
train the refiner (and through it the trunk's anchor features) like its own semantics. Every query head on the trunk's
anchors plateaued (tube 6.5, TrackOcc 6.4; with masks on the refined voxels 9.2), and 87% of the points in an anchor
touching an object belong to something else.

Inference, per frame: centres are the heatmap's 3 x 3 peaks of at least centre_thr, placed at their column plus its
offset. Each refined object voxel joins the centre nearest to its column plus that column's offset if it lies within
vote_dist, else it keeps no ID (which costs nothing in VPQ). A frame's centres, moved back by their flow and into the
previous frame, take the IDs of that frame's centres within match_dist (Hungarian). With max_gap > 0 (2 Nov), centres
still without an ID then take those of objects last seen 2 to max_gap + 1 frames before, within match_dist of where
their own flow, at constant velocity, puts them then, so an object missed in one frame keeps its ID; the rest start new
IDs. An ID's class is the argmax of its centres' mean class probabilities over the frames, given to all its voxels; its
score is their mean heatmap value.

The frames are in their own ego frames, as the labels are: flows cross frames with the planned ego motion (fut2cur,
frame t's ego frame to the current one). Shapes: N = T * B frame-major items, X x Y columns (200 x 200 of 0.4 m).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment

from .targets import field_targets
from .voxel_refiner import ResBlock, conv_gn


def between(fut2cur, src, dst, b, device):
    """4 x 4 transform (float64) from frame src's ego coordinates to frame dst's, item b."""
    def pose(t):
        return torch.as_tensor(fut2cur[t][b]).to(device=device, dtype=torch.float64)
    return torch.linalg.inv(pose(dst)) @ pose(src)


def move(xy, m):
    """Points xy [K, 2] (metres, on the ground) moved by the 4 x 4 transform m: [K, 2]."""
    p = torch.cat([xy.double(), xy.new_zeros(len(xy), 1).double(), xy.new_ones(len(xy), 1).double()], 1)
    return (p @ m.T)[:, :2].to(xy.dtype)


class FieldUNet(nn.Module):
    """The fields' own BEV decoder (decoder='unet', 2 Nov): three levels (0.4, 0.8 and 1.6 m columns), a receptive field
    of about +-10 m, which offsets to a large object's centre and a second's motion need. On the refiner's detached
    features the two-block body could not learn the fields (f2: object PQ 6.4 against f1's 8.5 at 0 s, epoch 3)."""

    def __init__(self, cin, hidden):
        super().__init__()
        self.stem = nn.Sequential(conv_gn(cin, hidden), ResBlock(hidden))
        self.down1 = nn.Sequential(conv_gn(hidden, hidden, stride=2), ResBlock(hidden), ResBlock(hidden))
        self.down2 = nn.Sequential(conv_gn(hidden, 2 * hidden, stride=2), ResBlock(2 * hidden), ResBlock(2 * hidden))
        self.up2 = nn.ConvTranspose2d(2 * hidden, hidden, 2, stride=2)
        self.dec2 = nn.Sequential(conv_gn(2 * hidden, hidden), ResBlock(hidden))
        self.up1 = nn.ConvTranspose2d(hidden, hidden, 2, stride=2)
        self.dec1 = nn.Sequential(conv_gn(2 * hidden, hidden), ResBlock(hidden))

    def forward(self, x):
        a = self.stem(x)
        b = self.down1(a)
        c = self.down2(b)
        b = self.dec2(torch.cat([b, self.up2(c)[..., :b.shape[-2], :b.shape[-1]]], 1))
        return self.dec1(torch.cat([a, self.up1(b)[..., :a.shape[-2], :a.shape[-1]]], 1))


def centre_focal(logits, target, mask, alpha=2, beta=4):
    """CenterNet's penalty-reduced focal loss of heatmap logits against target (1 at the centres) over mask, divided by
    the number of centres in it."""
    logits = logits.float()
    p = logits.sigmoid()
    pos, neg = (target == 1) & mask, (target < 1) & mask
    pos_loss = -(F.logsigmoid(logits) * (1 - p) ** alpha)[pos].sum()
    neg_loss = -(F.logsigmoid(-logits) * p ** alpha * (1 - target) ** beta)[neg].sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


@HEADS.register_module()
class InstanceFieldHead(BaseModule):
    needs_refined = True  # SparseWorldPanoptic puts the refiner's outputs in outs['refined'] and refines the voxels first

    def __init__(self, bev_dims=128, hidden=128, num_things=10, grid=(200, 200, 16),
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4), centre_weight=1.0, offset_weight=0.5,
                 cls_weight=1.0, flow_weight=0.2, min_radius=1, min_overlap=0.1, loss_ramp_iters=0, refiner_grad=1.0,
                 decoder='small', test_cfg=None, init_cfg=None):
        super().__init__(init_cfg)
        self.num_things, self.grid = num_things, tuple(grid)
        # the share of its gradient that reaches the refiner (SparseWorldPanoptic); f1's field losses cost its voxels
        self.refiner_grad = refiner_grad
        self.pc_range = tuple(float(v) for v in pc_range)
        self.weights = dict(centre=centre_weight, offset=offset_weight, cls=cls_weight, flow=flow_weight)
        self.min_radius, self.min_overlap, self.loss_ramp_iters = min_radius, min_overlap, loss_ramp_iters
        self.body = FieldUNet(bev_dims, hidden) if decoder == 'unet' else \
            nn.Sequential(conv_gn(bev_dims, hidden), ResBlock(hidden))
        self.centre = nn.Conv2d(hidden, 1, 1)
        nn.init.constant_(self.centre.bias, -2.19)  # CenterNet's prior: about 0.1 everywhere at the start
        self.offset = nn.Conv2d(hidden, 2, 1)
        self.cls = nn.Conv2d(hidden, num_things, 1)
        self.flow = nn.Sequential(conv_gn(2 * hidden, hidden), ResBlock(hidden), nn.Conv2d(hidden, 2, 1))
        self.test_cfg = dict(centre_thr=0.3, max_centres=200, vote_dist=2.0, match_dist=2.0, max_gap=0)
        self.test_cfg.update(test_cfg or {})
        # the ramp counts from this run's first step, as TubeQueryHead's
        self.register_buffer('num_iters', torch.zeros((), dtype=torch.long))
        self._ramp_start = None

    # ------------------------------------------------------------------ the fields
    def _columns(self, device):
        """Column centres [X, Y, 2] (metres)."""
        X, Y = self.grid[:2]
        lo = torch.tensor(self.pc_range[:2], device=device)
        size = (torch.tensor(self.pc_range[3:5], device=device) - lo) / torch.tensor([X, Y], device=device)
        ij = torch.stack(torch.meshgrid(torch.arange(X, device=device), torch.arange(Y, device=device), indexing='ij'), -1)
        return lo + (ij.float() + 0.5) * size

    def _warp_previous(self, h, fut2cur, T):
        """Frame t-1's features of h [N, C, X, Y] at frame t's columns, for t = 1..T-1: [N - B, C, X, Y]."""
        N, C, X, Y = h.shape
        B = N // T
        cols = self._columns(h.device).view(-1, 2)
        lo = torch.tensor(self.pc_range[:2], device=h.device)
        hi = torch.tensor(self.pc_range[3:5], device=h.device)
        out = []
        for t in range(1, T):
            for b in range(B):
                q = move(cols, between(fut2cur, t, t - 1, b, h.device))
                uv = ((q - lo) / (hi - lo) * 2 - 1).view(X, Y, 2).flip(-1)  # grid_sample: (along Y, along X)
                out.append(F.grid_sample(h[(t - 1) * B + b][None], uv[None], align_corners=False)[0])
        return torch.stack(out)

    def fields(self, bev, fut2cur, T):
        """Centre logits [N, X, Y], offsets [N, 2, X, Y] (metres), class logits [N, num_things, X, Y] and backward flows
        [N, 2, X, Y] (metres, in each frame's own coordinates; zero in frame 0) from the refiner's BEV features."""
        h = self.body(bev.float())
        offset = self.offset(h)
        flow = torch.zeros_like(offset)
        B = h.shape[0] // T
        if T > 1:
            flow = torch.cat([flow[:B], self.flow(torch.cat([h[B:], self._warp_previous(h, fut2cur, T)], 1))])
        return self.centre(h)[:, 0], offset, self.cls(h), flow

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Field losses. voxel_semantics / voxel_instances: [T*B, X, Y, Z], frame-major; outs['refined']['bev'] keeps
        its gradients when the refiner trains with the head."""
        T = len(steps)
        heat, offset, cls, flow = self.fields(outs['refined']['bev'], outs['fut2cur'], T)
        N, dev = heat.shape[0], heat.device
        B = N // T
        visible = outs.get('mask_camera')
        if visible is None:
            visible = torch.ones_like(voxel_semantics, dtype=torch.bool)
        pc_range = torch.tensor(self.pc_range, device=dev)
        tg = [field_targets(voxel_semantics[n], voxel_instances[n], visible[n], pc_range, self.num_things,
                            min_radius=self.min_radius, min_overlap=self.min_overlap) for n in range(N)]
        l_centre = centre_focal(heat, torch.stack([g['heat'] for g in tg]), torch.stack([g['seen'] for g in tg]))
        cols = self._columns(dev)
        zero = heat.sum() * 0
        l_off, l_cls, l_flow, n_cols, n_flow = zero, zero, zero, 0, 0
        for n, g in enumerate(tg):
            own = g['owner'] >= 0
            if not own.any():
                continue
            k = g['owner'][own]
            l_off = l_off + (offset[n].permute(1, 2, 0)[own] - (g['centres'][k, :2] - cols[own])).abs().sum()
            l_cls = l_cls + F.cross_entropy(cls[n].permute(1, 2, 0)[own], g['classes'][k] - 1, reduction='sum')
            n_cols += int(own.sum())
            t, b = divmod(n, B)
            prev = tg[n - B] if t > 0 else None
            if prev is None or not len(prev['ids']):
                continue
            j = torch.searchsorted(prev['ids'], g['ids']).clamp(max=len(prev['ids']) - 1)
            both = prev['ids'][j] == g['ids']                              # objects in this frame and the previous
            sel = own & both[g['owner'].clamp(min=0)]
            if not sel.any():
                continue
            # where each object's centre was in the previous frame, in this frame's coordinates, minus where it is
            motion = move(prev['centres'][j, :2], between(outs['fut2cur'], t - 1, t, b, dev)) - g['centres'][:, :2]
            l_flow = l_flow + (flow[n].permute(1, 2, 0)[sel] - motion[g['owner'][sel]]).abs().sum()
            n_flow += int(sel.sum())
        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0
        w = self.weights
        return dict(loss_field_centre=ramp * w['centre'] * l_centre,
                    loss_field_offset=ramp * w['offset'] * l_off / max(n_cols, 1),
                    loss_field_cls=ramp * w['cls'] * l_cls / max(n_cols, 1),
                    loss_field_flow=ramp * w['flow'] * l_flow / max(n_flow, 1))

    # ------------------------------------------------------------------ inference
    def _centres(self, heat, offset, cls, t, cols):
        """Frame t's centres: their columns [n, 2], heatmap scores [n], positions [n, 2] (metres) and class
        probabilities [n, num_things], at most max_centres, best first."""
        h = heat[t]
        keep = (h == F.max_pool2d(h[None, None], 3, stride=1, padding=1)[0, 0]) & (h >= self.test_cfg['centre_thr'])
        ij = keep.nonzero()
        score = h[keep]
        top = score.argsort(descending=True)[:self.test_cfg['max_centres']]
        ij, score = ij[top], score[top]
        i, j = ij.unbind(-1)
        return dict(ij=ij, score=score, xy=cols[i, j] + offset[t][:, i, j].T, probs=cls[t][:, i, j].T.softmax(-1))

    @torch.no_grad()
    def predict(self, outs, results, steps, **kwargs):
        """Instance IDs, classes and scores for SparseWorldHead.get_occ's results after refine_occupancy (one dict per
        frame, B = 1): inst_pred (ID per voxel, 0 = none), sem_pred (an ID's class on its voxels), inst_scores."""
        cfg, T = self.test_cfg, len(steps)
        heat, offset, cls, flow = self.fields(outs['refined']['bev'], outs['fut2cur'], T)
        heat, dev = heat.sigmoid(), heat.device
        cols = self._columns(dev)
        peaks, next_id, last = [], 1, {}  # last: ID -> (the frame it was last seen in, where, in frame 0's coordinates)
        for t in range(T):
            pk = self._centres(heat, offset, cls, t, cols)
            n = len(pk['score'])
            ids = torch.zeros(n, dtype=torch.long, device=dev)
            i, j = pk['ij'].unbind(-1)
            before = pk['xy'] + flow[t][:, i, j].T                    # where each was in frame t-1, in frame t's coordinates
            if t > 0 and n and len(peaks[-1]['score']):
                back = move(before, between(outs['fut2cur'], t, t - 1, 0, dev))
                d = torch.cdist(back, peaks[-1]['xy'])
                r, c = linear_sum_assignment(d.cpu().numpy())
                ok = d[r, c].cpu().numpy() <= cfg['match_dist']
                ids[torch.as_tensor(r[ok], device=dev)] = peaks[-1]['ids'][torch.as_tensor(c[ok], device=dev)]
            to_cur = between(outs['fut2cur'], t, 0, 0, dev)
            world = move(pk['xy'], to_cur)
            lost = [(k, s, p) for k, (s, p) in last.items() if t - 1 - cfg['max_gap'] <= s < t - 1]
            free = (ids == 0).nonzero()[:, 0]
            if lost and len(free):
                v = world[free] - move(before[free], to_cur)                                     # per frame
                gap = torch.tensor([t - s for _, s, _ in lost], device=dev, dtype=v.dtype)
                d = (world[free, None] - gap[:, None] * v[:, None] - torch.stack([p for _, _, p in lost])).norm(dim=-1)
                r, c = linear_sum_assignment(d.cpu().numpy())
                ok = d[r, c].cpu().numpy() <= cfg['match_dist']
                ids[free[torch.as_tensor(r[ok], device=dev)]] = torch.tensor([lost[k][0] for k in c[ok]],
                                                                             dtype=torch.long, device=dev)
            new = ids == 0
            ids[new] = torch.arange(next_id, next_id + int(new.sum()), device=dev)
            next_id += int(new.sum())
            last.update({k: (t, p) for k, p in zip(ids.tolist(), world)})
            pk['ids'] = ids
            peaks.append(pk)
        all_ids = torch.cat([pk['ids'] for pk in peaks])
        count = torch.bincount(all_ids, minlength=next_id).clamp(min=1).float()
        probs = torch.zeros(next_id, self.num_things, device=dev).index_add_(0, all_ids, torch.cat([pk['probs'] for pk in peaks]))
        id_class = probs.argmax(1) + 1                                                     # Occ3D class per ID
        id_score = torch.zeros(next_id, device=dev).index_add_(0, all_ids, torch.cat([pk['score'] for pk in peaks])) / count
        inst_scores = {int(i): float(id_score[i]) for i in all_ids.unique().tolist()}
        for t, r in enumerate(results):
            loc = torch.as_tensor(np.asarray(r['occ_loc']).reshape(-1, 3).astype(np.int64), device=dev)
            sem = torch.as_tensor(np.asarray(r['sem_pred']).astype(np.int64), device=dev)
            inst = torch.zeros_like(sem)
            thing = (sem >= 1) & (sem <= self.num_things)
            pk = peaks[t]
            if thing.any() and len(pk['score']):
                x, y = loc[thing, 0], loc[thing, 1]
                dist, best = torch.cdist(cols[x, y] + offset[t][:, x, y].T, pk['xy']).min(1)
                vid = torch.where(dist <= cfg['vote_dist'], pk['ids'][best], torch.zeros_like(best))
                inst[thing] = vid
                sem[thing] = torch.where(vid > 0, id_class[vid], sem[thing])
            r['inst_pred'] = inst.cpu().numpy().astype(np.uint16)
            r['sem_pred'] = sem.cpu().numpy().astype(np.asarray(r['sem_pred']).dtype)
            r['inst_scores'] = inst_scores
        return results
