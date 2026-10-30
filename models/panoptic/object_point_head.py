"""Object anchors that own their points (A9, docs/panoptic_plan.md, 27 Oct): panoptic set prediction of points.

SparseWorld-TC forecasts occupancy as point sets: 600 scene anchors refine 128 points each per forecast frame, under a
class-blind Chamfer. Here K object anchors run through their own copy of the trunk's decoder (attach_decoder; the
released weights: image sampling at their points, temporal and self-attention, the ego-plan MLN, point refinement),
and each is one object's tube: Hungarian-matched to a true object over all frames, it has one class, and in every
frame its own points are that object's voxels. Losses after every layer, per matched pair and frame where the object
is visible: a Chamfer between the anchor's points and the object's camera-visible voxels, both ways; a per-point focal
loss (the object's class on points whose nearest visible voxel within max_target_dist is the object's, nothing on the
rest); a class cross-entropy per anchor. The trunk stays frozen, so the scene forecast is the released one.

Inference: kept anchors (a thing class above score_thr) put their points scoring above point_thr into voxels; a voxel
claimed by several goes to the anchor with most points in it; an anchor left with less than overlap_thr of its voxels
is dropped (Mask2Former). A claimed voxel takes the anchor's class and ID (index + 1, the same in every frame) and is
added to the forecast if the trunk had it free. The trunk's other voxels keep their class, without an ID.

Why (27 Oct): half of all objects at 0 s are lost before any head runs (27.1% lie within one voxel of the forecast's
occupancy, 22.8% have none near), the class-blind Chamfer weighs a pedestrian's voxels like as many road voxels, and
anchors touching an object hold mostly other points (bloat: 9.7% of the objects at 0 s).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment
from torchvision.ops import sigmoid_focal_loss

from .targets import nearest_gt, occupied_voxels

FREE = 17


def padded_objects(centres, ids, gt_ids, limit, generator=None):
    """Voxel centres per object [G, V, 3] (zero-padded, at most `limit` per object, a random subset beyond)
    and their mask [G, V]."""
    per_obj = []
    for g in gt_ids:
        c = centres[ids == g]
        if len(c) > limit:
            c = c[torch.randperm(len(c), generator=generator, device='cpu')[:limit].to(c.device)]
        per_obj.append(c)
    V = max([len(c) for c in per_obj] + [1])
    out = centres.new_zeros(len(per_obj), V, 3)
    mask = torch.zeros(len(per_obj), V, dtype=torch.bool, device=centres.device)
    for i, c in enumerate(per_obj):
        out[i, :len(c)], mask[i, :len(c)] = c, True
    return out, mask


def chamfer_pairs(points, voxels, mask):
    """Chamfer per pair, both ways: points [M, P, 3] and voxels [M, V, 3] with mask [M, V] (each row at least
    one voxel) -> mean point-to-nearest-voxel + mean voxel-to-nearest-point distances [M]."""
    d = torch.cdist(points, voxels)                                               # [M, P, V]
    p2v = d.masked_fill(~mask[:, None], float('inf')).min(-1).values.mean(-1)
    v2p = (d.min(1).values * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return p2v + v2p


@HEADS.register_module()
class ObjectPointHead(BaseModule):
    def __init__(self, num_queries=200, num_classes=10, embed_dims=256, num_sem_classes=17,
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4), voxel_size=0.4, max_target_dist=0.6,
                 class_weight=2.0, chamfer_weight=1.0, point_weight=2.0, no_object_weight=0.1,
                 cost_voxels=32, loss_voxels=256, loss_ramp_iters=0, proposals=False, num_learned=50,
                 proposal_thr=0.5, test_cfg=None, init_cfg=None):
        super().__init__(init_cfg)
        self.num_queries, self.num_classes, self.num_sem_classes = num_queries, num_classes, num_sem_classes
        self.voxel_size, self.max_target_dist = voxel_size, max_target_dist
        self.class_weight, self.chamfer_weight, self.point_weight = class_weight, chamfer_weight, point_weight
        self.cost_voxels, self.loss_voxels, self.loss_ramp_iters = cost_voxels, loss_voxels, loss_ramp_iters
        self.test_cfg = dict(score_thr=0.5, point_thr=0.5, overlap_thr=0.5)
        self.test_cfg.update(test_cfg or {})
        # the object anchors' start points and features (the start points come from the released scene anchors',
        # tools/panoptic/convert_obj_decoder.py); their decoder is attached by SparseWorldPanoptic
        self.obj_init_points = nn.Embedding(num_queries, 3)
        nn.init.uniform_(self.obj_init_points.weight, 0, 1)
        self.obj_query_feat = nn.Embedding(num_queries, embed_dims)
        nn.init.zeros_(self.obj_query_feat.weight)
        # proposals (27 Oct, two-stage as in Deformable DETR / DINO): after num_learned learned anchors, the others
        # start where the frozen trunk forecasts object points at 0 s: at the centroid of the object points of its
        # anchors with the most of them, their final features through a zero-initialised projection added to the
        # slot's own. With learned starts only, epoch 1 found 0.1% of the objects: the matched anchors began metres
        # away (Chamfer 10 voxels after an epoch)
        self.proposals, self.num_learned, self.proposal_thr = proposals, num_learned, proposal_thr
        if proposals:
            self.proposal_feat = nn.Linear(embed_dims, embed_dims)
            nn.init.zeros_(self.proposal_feat.weight)
            nn.init.zeros_(self.proposal_feat.bias)
        self.decoder_norm = nn.LayerNorm(embed_dims)
        self.class_embed = nn.Linear(embed_dims, num_classes + 1)
        self.obj_transformer = None
        self.register_buffer('pc_range', torch.tensor(pc_range, dtype=torch.float32))
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = no_object_weight
        self.register_buffer('empty_weight', empty_weight)
        self.register_buffer('num_iters', torch.zeros((), dtype=torch.long))
        self._ramp_start = None

    def attach_decoder(self, transformer):
        """The object anchors' decoder: a copy of the trunk's SparseWorldTransformer."""
        transformer.decoder.return_query_feats = True
        transformer.decoder.instance_tokens = None
        self.obj_transformer = transformer

    # ------------------------------------------------------------------ shared parts
    def _run_decoder(self, outs):
        """Per layer: point class logits [T*B, K, P, S], normalised points [T*B, K, P, 3] and features
        [T*B, K, C] of the object anchors (frame-major, as the trunk's)."""
        pts, feat = self._start(outs, outs['neck_feats'][0].shape[0])
        return self.obj_transformer(pts, feat, list(outs['neck_feats']), img_metas=outs['img_metas'],
                                    fut2cur=outs['fut2cur'], fut_list=outs['fut_list'])

    def _start(self, outs, B):
        """The object anchors' start points [B, K, 1, 3] (normalised) and features [B, K, C]."""
        pts = self.obj_init_points.weight[None, :, None, :].repeat(B, 1, 1, 1)
        feat = self.obj_query_feat.weight[None].repeat(B, 1, 1)
        if not self.proposals:
            return pts, feat
        L, n = self.num_learned, self.num_queries - self.num_learned
        trunk_pts = outs['all_refine_pts'][-1][:B].detach().float().clamp(0, 1)                  # frame 0: [B, A, P, 3]
        thing = outs['all_cls_scores'][-1][:B].detach().float().sigmoid()[..., 1:self.num_classes + 1].max(-1).values
        on = (thing > self.proposal_thr).float()                                                 # [B, A, P]
        top = (thing * on).sum(-1).topk(min(n, on.shape[1]), dim=1).indices                       # [B, n]
        has = on.sum(-1).gather(1, top) > 0
        centroid = (trunk_pts * on[..., None]).sum(2) / on.sum(2).clamp(min=1)[..., None]       # [B, A, 3]
        start = torch.where(has[..., None], centroid.gather(1, top[..., None].expand(-1, -1, 3)), pts[:, L:L + top.shape[1], 0])
        trunk_feat = outs['query_feat'][:B].detach().float()                                     # [B, A, C]
        extra = self.proposal_feat(trunk_feat.gather(1, top[..., None].expand(-1, -1, trunk_feat.shape[-1])))
        pts = torch.cat([pts[:, :L], start[:, :, None], pts[:, L + top.shape[1]:]], 1)
        feat = torch.cat([feat[:, :L], feat[:, L:L + top.shape[1]] + extra * has[..., None], feat[:, L + top.shape[1]:]], 1)
        return pts, feat

    def _tube_logits(self, feats, T):
        """Class logits per tube [B, K, ncls + 1]: the frames' logits averaged."""
        logits = self.class_embed(self.decoder_norm(feats.float()))                  # [T*B, K, ncls + 1]
        return logits.reshape(T, -1, *logits.shape[1:]).mean(0)

    def _metres(self, pts):
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        return pts.float().clamp(0, 1) * (hi - lo) + lo

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Instance losses after every layer. voxel_semantics / voxel_instances: [T*B, X, Y, Z], frame-major;
        outs['mask_camera'] (same shape) limits the targets to the camera-visible voxels."""
        T = len(steps)
        cls_scores, refine_pts, feats = self._run_decoder(outs)
        return self._losses(cls_scores, refine_pts, feats, voxel_semantics, voxel_instances, outs.get('mask_camera'), T)

    def _losses(self, cls_scores, refine_pts, feats, voxel_semantics, voxel_instances, mask_camera, T):
        B = voxel_semantics.shape[0] // T
        samples = [self._sample_targets(voxel_semantics, voxel_instances, mask_camera, b, B, T) for b in range(B)]
        with torch.no_grad():  # matching on the last layer, kept for every layer: the anchor is the object
            pts_last = self._metres(refine_pts[-1]).reshape(T, B, *refine_pts[-1].shape[1:])
            logits_last = self._tube_logits(feats[-1], T)
            matches = [self._match(logits_last[b], pts_last[:, b], s) for b, s in enumerate(samples)]

        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0

        losses = {}
        for layer, (cls_l, pts_l, feat_l) in enumerate(zip(cls_scores, refine_pts, feats)):
            l_cls, l_cham, l_point = self._layer_losses(cls_l, pts_l, feat_l, samples, matches, T, B)
            prefix = '' if layer == len(feats) - 1 else f'd{layer}.'
            losses[f'{prefix}loss_obj_cls'] = ramp * self.class_weight * l_cls
            losses[f'{prefix}loss_obj_chamfer'] = ramp * self.chamfer_weight * l_cham
            losses[f'{prefix}loss_obj_point'] = ramp * self.point_weight * l_point
        return losses

    def _sample_targets(self, voxel_semantics, voxel_instances, mask_camera, b, B, T):
        """Per frame the visible occupied voxels (centres in metres, IDs); the sample's objects (visible in at
        least one frame), their classes, presence per frame [T, G], and their voxels padded per frame."""
        frames, classes = [], {}
        for t in range(T):
            sem, inst = voxel_semantics[t * B + b], voxel_instances[t * B + b]
            if mask_camera is not None:
                sem = torch.where(mask_camera[t * B + b].bool(), sem, torch.full_like(sem, FREE))
            centres, cls, ids = occupied_voxels(sem, inst, self.pc_range, FREE)
            thing = (ids > 0) & (cls >= 1) & (cls <= self.num_classes)
            for i, c in zip(ids[thing].tolist(), cls[thing].tolist()):
                classes.setdefault(i, c)
            frames.append(dict(centres=centres, ids=torch.where(thing, ids, torch.zeros_like(ids))))
        gt_ids = sorted(classes)
        dev = self.pc_range.device
        present = torch.tensor([[bool((f['ids'] == g).any()) for g in gt_ids] for f in frames], dtype=torch.bool,
                               device=dev).reshape(T, len(gt_ids))
        for f in frames:
            f['cost_vox'] = padded_objects(f['centres'], f['ids'], gt_ids, self.cost_voxels)
            f['loss_vox'] = padded_objects(f['centres'], f['ids'], gt_ids, self.loss_voxels)
        return dict(frames=frames, gt_ids=torch.tensor(gt_ids, dtype=torch.long, device=dev), present=present,
                    gt_cls=torch.tensor([classes[g] - 1 for g in gt_ids], dtype=torch.long, device=dev))

    def _match(self, logits, pts, s):
        """Anchor and object indices of the Hungarian matching: class cost plus the Chamfer between each anchor's
        points and each object's voxels (in voxels), averaged over the frames where the object is visible.
        logits [K, ncls + 1], pts [T, K, P, 3] in metres."""
        G = len(s['gt_ids'])
        empty = torch.zeros(0, dtype=torch.long, device=pts.device)
        if G == 0:
            return empty, empty
        K, P = pts.shape[1:3]
        cham = pts.new_zeros(K, G)
        for t, f in enumerate(s['frames']):
            vox, mask = f['cost_vox']
            if not s['present'][t].any():
                continue
            d = torch.cdist(pts[t].reshape(K * P, 3), vox.reshape(-1, 3)).view(K, P, G, -1)
            p2v = d.masked_fill(~mask[None, None], float('inf')).min(-1).values.mean(1)      # [K, G]
            v2p = (d.min(1).values * mask[None]).sum(-1) / mask.sum(-1).clamp(min=1)[None]   # [K, G]
            cham += torch.where(s['present'][t][None], p2v + v2p, torch.zeros_like(p2v))
        cham = cham / s['present'].sum(0).clamp(min=1)[None] / self.voxel_size
        cost = -self.class_weight * logits.float().softmax(-1)[:, s['gt_cls']] + self.chamfer_weight * cham
        q, g = linear_sum_assignment(cost.cpu().numpy())
        return torch.as_tensor(q, dtype=torch.long, device=pts.device), torch.as_tensor(g, dtype=torch.long,
                                                                                         device=pts.device)

    def _layer_losses(self, cls_l, pts_l, feat_l, samples, matches, T, B):
        """Class, Chamfer and point losses of one layer, over the batch."""
        logits = self._tube_logits(feat_l, T)                                       # [B, K, ncls + 1]
        pts = self._metres(pts_l).reshape(T, B, *pts_l.shape[1:])                   # [T, B, K, P, 3]
        cls_l = cls_l.float().reshape(T, B, *cls_l.shape[1:])                       # [T, B, K, P, S]
        zero = pts.sum() * 0
        l_cls, cham_sum, n_cham, point_sum, n_points = zero, zero, 0, zero, 0
        for b, (s, (q, g)) in enumerate(zip(samples, matches)):
            target = torch.full((logits.shape[1],), self.num_classes, dtype=torch.long, device=logits.device)
            target[q] = s['gt_cls'][g]
            l_cls = l_cls + F.cross_entropy(logits[b], target, weight=self.empty_weight)
            if len(q) == 0:
                continue
            for t, f in enumerate(s['frames']):
                vis = s['present'][t][g]                                             # [M]
                if vis.any():
                    vox, mask = f['loss_vox']
                    cham = chamfer_pairs(pts[t, b, q[vis]], vox[g[vis]], mask[g[vis]]) / self.voxel_size
                    cham_sum, n_cham = cham_sum + cham.sum(), n_cham + int(vis.sum())
                # per point: the object's class where its nearest visible voxel (within reach) is the object's
                P = pts.shape[3]
                tgt = torch.zeros_like(cls_l[t, b, q])                               # [M, P, S]
                if len(f['centres']):
                    idx, dist = nearest_gt(pts[t, b, q].reshape(-1, 3).detach(), f['centres'])
                    on = ((f['ids'][idx] == s['gt_ids'][g].repeat_interleave(P)) & (dist <= self.max_target_dist))
                    m_idx, p_idx = on.view(len(q), P).nonzero(as_tuple=True)
                    tgt[m_idx, p_idx, s['gt_cls'][g][m_idx] + 1] = 1.0                 # channel = Occ3D class
                point_sum = point_sum + sigmoid_focal_loss(cls_l[t, b, q], tgt, alpha=0.25, gamma=2.0, reduction='sum')
                n_points += len(q) * P
        # per matched point: by the positives it would explode while the anchors are still off their objects
        return l_cls / B, cham_sum / max(n_cham, 1), point_sum / max(n_points, 1)

    # ------------------------------------------------------------------ inference
    def predict(self, outs, results, steps, **kwargs):
        """Add instance IDs (and the object voxels the trunk left free) to SparseWorldHead.get_occ's results
        (one dict per frame, B = 1)."""
        T = len(steps)
        cls_scores, refine_pts, feats = self._run_decoder(outs)
        return self._predict(cls_scores[-1], refine_pts[-1], feats[-1], results, T)

    def _predict(self, cls_last, pts_last, feat_last, results, T):
        cfg = self.test_cfg
        probs = self._tube_logits(feat_last, T)[0].softmax(-1)                     # [K, ncls + 1]
        scores, labels = probs.max(-1)
        kept = ((labels < self.num_classes) & (scores > cfg['score_thr'])).nonzero().squeeze(1)
        pts = self._metres(pts_last)                                                # [T, K, P, 3]
        point_prob = cls_last.float().sigmoid()                                     # [T, K, P, S]
        lo = self.pc_range[:3]
        grid = torch.round((self.pc_range[3:] - lo) / self.voxel_size).long()
        Kk, P, dev = len(kept), pts.shape[2], pts.device
        occ_cls = labels[kept] + 1                                                  # Occ3D class per kept anchor
        claims = []
        n_orig, n_final, prob_sum, n_on = (torch.zeros(Kk, device=dev) for _ in range(4))
        for t in range(T):
            p = pts[t, kept]                                                        # [Kk, P, 3]
            prob = point_prob[t, kept].gather(-1, occ_cls[:, None, None].expand(-1, P, 1))[..., 0]   # [Kk, P]
            vox = torch.floor((p - lo) / self.voxel_size).long()
            on = (prob >= cfg['point_thr']) & ((vox >= 0) & (vox < grid)).all(-1)
            lin = (vox[..., 0] * grid[1] + vox[..., 1]) * grid[2] + vox[..., 2]
            j = torch.arange(Kk, device=dev)[:, None].expand(-1, P)
            prob_sum += (prob * on).sum(1)
            n_on += on.sum(1)
            keys, counts = torch.unique(lin[on] * max(Kk, 1) + j[on], return_counts=True)
            v, a = torch.div(keys, max(Kk, 1), rounding_mode='floor'), keys % max(Kk, 1)
            n_orig += torch.bincount(a, minlength=Kk).float()
            # each voxel to the anchor with most points in it (ties: the higher score)
            order = torch.argsort(v.double() * 1e6 + counts.double() * 10 + scores[kept][a].double())
            v, a = v[order], a[order]
            last = torch.ones_like(v, dtype=torch.bool)
            last[:-1] = v[1:] != v[:-1]
            claims.append((v[last], a[last]))
            n_final += torch.bincount(a[last], minlength=Kk).float()
        keep = (n_final > 0) & (n_final >= cfg['overlap_thr'] * n_orig)              # Mask2Former's overlap filter
        mean_prob = prob_sum / n_on.clamp(min=1)
        inst_scores = {int(kept[j]) + 1: float(scores[kept[j]] * mean_prob[j]) for j in range(Kk) if keep[j]}
        for t in range(T):
            v, a = claims[t]
            ok = keep[a] if len(a) else torch.zeros(0, dtype=torch.bool, device=pts.device)
            self._write(results[t], v[ok].cpu().numpy(), (kept[a[ok]] + 1).cpu().numpy(),
                        occ_cls[a[ok]].cpu().numpy(), grid.tolist())
            results[t]['inst_scores'] = inst_scores
        return results

    @staticmethod
    def _write(result, lin, ids, classes, grid):
        """Claimed voxels (flat indices lin, with IDs and classes) into one frame's sparse result; voxels the trunk
        had free are appended (free in its own copy, sem_pred_trunk)."""
        loc = np.asarray(result['occ_loc']).reshape(-1, 3).astype(np.int64)
        sem = np.asarray(result['sem_pred']).copy()
        inst = np.zeros(len(loc), dtype=np.int64)
        have = (loc[:, 0] * grid[1] + loc[:, 1]) * grid[2] + loc[:, 2]
        if len(have):
            order = np.argsort(have)
            pos = np.clip(np.searchsorted(have[order], lin), 0, len(have) - 1)
            found = have[order][pos] == lin
            rows = order[pos[found]]
        else:
            found, rows = np.zeros(len(lin), dtype=bool), np.zeros(0, dtype=np.int64)
        sem[rows], inst[rows] = classes[found], ids[found]
        new = lin[~found]
        new_loc = np.stack([new // (grid[1] * grid[2]), (new // grid[2]) % grid[1], new % grid[2]], -1)
        result['occ_loc'] = np.concatenate([loc, new_loc]).astype(np.asarray(result['occ_loc']).dtype)
        result['sem_pred'] = np.concatenate([sem, classes[~found]]).astype(np.asarray(result['sem_pred']).dtype)
        result['inst_pred'] = np.concatenate([inst, ids[~found]]).astype(np.uint16)
        if 'sem_pred_trunk' in result:
            trunk = np.asarray(result['sem_pred_trunk'])
            result['sem_pred_trunk'] = np.concatenate([trunk, np.full(len(new), FREE, dtype=trunk.dtype)])
