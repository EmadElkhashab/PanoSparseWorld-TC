"""Tube queries: a Mask2Former-style instance branch on SparseWorld-TC's forecast anchors.

K learned queries attend to the final anchor features of every forecast frame. Each query
predicts one class, shared over time, and per frame a centre, a size and a mask over the
trunk's predicted points. One query is one object in all frames, so instance IDs hold across
the forecast by construction (docs/panoptic_plan.md, WP4).

Mask logit of query k for point x in frame t:
    m_kt · E(x) - 1/2 * || (x - c_kt) / s_kt ||^2
E(x) embeds the point (anchor feature, position, the trunk's class scores); the Gaussian
term localises the mask around the query's centre c_kt with per-axis size s_kt. Without it a
dot product with shared point embeddings cannot single out one of ~25 objects in an
80 m x 80 m scene (a 40-epoch overfit run on 29 samples stalled at dice 0.25).

Shapes: B samples, T frames, A anchors per frame (600), P points per anchor (128),
C channels (256), K queries (200), S semantic classes (17). Classifier classes 0..9 are the
Occ3D thing classes 1..10; index num_classes is "no object".
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS

from ..utils import MLN
from .losses import dice_loss, importance_indices, sample_valid, sigmoid_ce_loss
from .matcher import hungarian_match
from .targets import point_targets


def sine_encoding(x, num_freqs):
    """NeRF-style encoding of coordinates x [..., 3] in [0, 1] -> [..., 3 + 6 * num_freqs]."""
    freqs = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * math.pi
    angles = x[..., None] * freqs
    return torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)


def time_encoding(steps, dims):
    """Sinusoidal encoding of keyframe steps (e.g. [0, 2, 4, 6]) -> [T, dims], as the trunk's."""
    steps = torch.as_tensor(steps, dtype=torch.float32)
    half = dims // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
    angles = steps[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def mlp(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class _ScaleGrad(torch.autograd.Function):
    """Identity on the way forward; multiplies the gradient by `scale` on the way back."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


def grad_scale(x, scale):
    """x unchanged, with the gradient flowing back through it multiplied by `scale`
    (0 detaches; 1, or an input without gradient, is a no-op)."""
    if scale == 1.0 or not x.requires_grad:
        return x
    return x.detach() if scale == 0 else _ScaleGrad.apply(x, scale)


def gaussian_term(xyz, centre, scale):
    """-1/2 ||(x - c) / s||^2 between points xyz [..., n, 3] and centres/sizes [..., 3]."""
    return -0.5 * (((xyz - centre[..., None, :]) / scale[..., None, :]) ** 2).sum(-1)


class TubeDecoderLayer(nn.Module):
    """Masked cross-attention to the anchors of all frames, self-attention, FFN (Mask2Former order)."""

    def __init__(self, dims, num_heads, ffn_dims, dropout=0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dims, num_heads, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dims, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dims, ffn_dims), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(ffn_dims, dims))
        self.norms = nn.ModuleList([nn.LayerNorm(dims) for _ in range(3)])

    def forward(self, q, q_pos, mem, mem_pos, attn_mask):
        q = self.norms[0](q + self.cross_attn(q + q_pos, mem + mem_pos, mem, attn_mask=attn_mask,
                                              need_weights=False)[0])
        q = self.norms[1](q + self.self_attn(q + q_pos, q + q_pos, q, need_weights=False)[0])
        return self.norms[2](q + self.ffn(q))


@HEADS.register_module()
class TubeQueryHead(BaseModule):
    def __init__(self,
                 num_queries=200,
                 num_classes=10,
                 embed_dims=256,
                 num_layers=6,
                 num_heads=8,
                 ffn_dims=2048,
                 dropout=0.0,
                 num_sem_classes=17,
                 num_freqs=10,
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 voxel_size=0.4,
                 init_scale=2.0,
                 num_points=12544,
                 oversample_ratio=3.0,
                 importance_ratio=0.75,
                 max_target_dist=0.6,
                 far_negatives=False,
                 class_weight=2.0,
                 mask_weight=5.0,
                 dice_weight=5.0,
                 centre_weight=5.0,
                 no_object_weight=0.1,
                 loss_ramp_iters=0,
                 trunk_grad_scale=1.0,
                 trunk_grad_inputs=('feat', 'pts', 'sem'),
                 traj_mln=False,
                 traj_condition='plan',
                 test_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        # factor on the instance-loss gradients that reach the trunk when it trains (S3, WP5b), and
        # the trunk outputs they pass through: anchor features, point positions, semantic scores
        self.trunk_grad_scale = trunk_grad_scale
        self.trunk_grad_inputs = tuple(trunk_grad_inputs)
        self.num_queries, self.num_classes, self.embed_dims = num_queries, num_classes, embed_dims
        self.num_heads, self.num_freqs, self.voxel_size, self.init_scale = num_heads, num_freqs, voxel_size, init_scale
        self.num_points, self.oversample_ratio, self.importance_ratio = num_points, oversample_ratio, importance_ratio
        self.max_target_dist = max_target_dist
        # far_negatives (24 Oct): the mask losses also see the points farther than max_target_dist from every true
        # voxel, as no object's. Without it they are never sampled, and at inference the masks claim them freely:
        # 60-65% of the extra voxels of bloated segments are free space in the labels (A5 and proto-warm-img)
        self.far_negatives = far_negatives
        self.class_weight, self.mask_weight, self.dice_weight = class_weight, mask_weight, dice_weight
        self.centre_weight = centre_weight
        self.loss_ramp_iters = loss_ramp_iters
        # fill_holes: thing voxels no query claims (the trunk's padding, mostly) take a neighbour's ID;
        # veto_refused (24 Oct): except voxels whose kept points the masks refuse (best mask below mask_thr), so
        # that points the far negatives teach the masks to reject do not get the ID back from a neighbour
        self.test_cfg = dict(score_thr=0.5, mask_thr=0.5, overlap_thr=0.8, merge='query', fill_holes=True,
                             veto_refused=False)
        self.test_cfg.update(test_cfg or {})

        pe_dims = 3 + 6 * num_freqs
        self.query_feat = nn.Embedding(num_queries, embed_dims)
        self.query_pos = nn.Embedding(num_queries, embed_dims)
        # reference centre per query (normalised, as logits); the layers predict per-frame offsets
        self.ref_logits = nn.Parameter(torch.logit(torch.rand(num_queries, 3) * 0.8 + 0.1))
        self.anchor_in = nn.Sequential(nn.Linear(embed_dims, embed_dims), nn.LayerNorm(embed_dims))
        self.anchor_pos = mlp([pe_dims, embed_dims, embed_dims])
        self.time_proj = nn.Linear(embed_dims, embed_dims)
        self.point_embed = mlp([embed_dims + pe_dims + num_sem_classes, embed_dims, embed_dims])
        self.layers = nn.ModuleList([TubeDecoderLayer(embed_dims, num_heads, ffn_dims, dropout)
                                     for _ in range(num_layers)])
        self.decoder_norm = nn.LayerNorm(embed_dims)
        self.class_embed = nn.Linear(embed_dims, num_classes + 1)
        self.mask_embed = mlp([embed_dims] * 4)
        self.geometry_embed = mlp([embed_dims, embed_dims, 6])   # centre offset (3) and log size (3)
        # A5: the trunk's trajectory MLN on the per-frame query embeddings, conditioned on each
        # frame's planned ego transform fut2cur (4x4, flattened)
        self.traj_mln = MLN(16, embed_dims) if traj_mln else None
        # 'constant' feeds the MLN zeros instead of the plan: a LayerNorm with a learned gain and bias
        # (A5's control, which tells the trajectory apart from the normalisation)
        self.traj_condition = traj_condition
        self._traj = None

        self.register_buffer('pc_range', torch.tensor(pc_range, dtype=torch.float32))
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = no_object_weight
        self.register_buffer('empty_weight', empty_weight)
        self.register_buffer('num_iters', torch.zeros((), dtype=torch.long))
        # the ramp counts from this run's first step: num_iters comes back from the loaded
        # checkpoint (S2 ends at about 127k), which would skip the ramp entirely
        self._ramp_start = None

    # ------------------------------------------------------------------ shared parts
    def _inputs(self, outs, num_frames):
        """Trunk outputs -> anchor features [B,T,A,C], points normalised [B,T,A,P,3] and in
        metres, and per-point semantic probabilities [B,T,A,P,S]."""
        def split(x, name):  # [T*B, ...] frame-major -> [B, T, ...]
            x = x.reshape(num_frames, x.shape[0] // num_frames, *x.shape[1:]).transpose(0, 1).float()
            return grad_scale(x, self.trunk_grad_scale if name in self.trunk_grad_inputs else 0)

        self._traj = torch.stack([m.float() for m in outs['fut2cur']], 1).flatten(2) \
            if self.traj_mln is not None else None                                      # [B, T, 16]
        if self._traj is not None and self.traj_condition == 'constant':
            self._traj = torch.zeros_like(self._traj)
        feats = split(outs['query_feat'], 'feat')
        pts = split(outs['all_refine_pts'][-1], 'pts')
        sem = split(outs['all_cls_scores'][-1], 'sem').sigmoid()
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        return feats, pts.clamp(0, 1), sem, pts * (hi - lo) + lo

    def _point_embed(self, feats, pts_n, sem_p, idx):
        """Embeddings [n, C] of the points idx (flat index a * P + p) of one frame.
        feats [A, C], pts_n [A, P, 3], sem_p [A, P, S]."""
        a = torch.div(idx, pts_n.shape[1], rounding_mode='floor')
        x = torch.cat([feats[a], sine_encoding(pts_n.flatten(0, 1)[idx], self.num_freqs),
                       sem_p.flatten(0, 1)[idx]], dim=-1)
        return self.point_embed(x)

    @staticmethod
    def _mask_logits(m, emb, centre, scale, xyz):
        """Mask logits [M, n] of queries (m [M, C], centre / scale [M, 3] in metres) at points
        (emb [n, C], xyz [n, 3] in metres)."""
        return m @ emb.T + gaussian_term(xyz[None], centre, scale)

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        """Predictions after the query initialisation and after every layer: a list of dicts with
        cls [B, K, ncls+1], m [B, K, T, C], centre_n / centre_m / scale [B, K, T, 3]."""
        B = feats.shape[0]
        q = self.query_feat.weight[None].expand(B, -1, -1)
        q_pos = self.query_pos.weight[None].expand(B, -1, -1)
        return self._run_decoder(q, q_pos, self.ref_logits[None, :, None],
                                 self._memory(feats, pts_n, sem_p, pts_m, steps))

    def _memory(self, feats, pts_n, sem_p, pts_m, steps):
        """What the decoder reads: time encodings te [T, C], the anchors of all frames as keys mem
        [B, T*A, C] with positions mem_pos, their embeddings [B, T, A, C] and centres [B, T, A, 3] (m)."""
        centres_n = pts_n.mean(3)                                                 # [B, T, A, 3]
        te = self.time_proj(time_encoding(steps, self.embed_dims).to(feats))      # [T, C]
        mem = self.anchor_in(feats).flatten(1, 2)                                 # [B, T*A, C]
        mem_pos = (self.anchor_pos(sine_encoding(centres_n, self.num_freqs)) + te[None, :, None]).flatten(1, 2)
        anchor_emb = self.point_embed(torch.cat(
            [feats, sine_encoding(centres_n, self.num_freqs), sem_p.mean(3)], dim=-1))  # [B, T, A, C]
        return dict(te=te, mem=mem, mem_pos=mem_pos, anchor_emb=anchor_emb, anchor_xyz=pts_m.mean(3), traj=self._traj)

    def _run_decoder(self, q, q_pos, ref, memory):
        """Predictions of the queries q [B, K, C] at positions q_pos, around the reference centres
        ref (logits of normalised positions, broadcastable to [B, K, T, 3]): after the start and
        after every layer."""
        args = memory['te'], memory['anchor_emb'], memory['anchor_xyz'], ref, memory['traj']
        pred, attn = self._predict(q, *args)
        preds = [pred]
        for layer in self.layers:
            q = layer(q, q_pos, memory['mem'], memory['mem_pos'], attn)
            pred, attn = self._predict(q, *args)
            preds.append(pred)
        return preds

    def _predict(self, q, te, anchor_emb, anchor_xyz, ref, traj=None):
        qn = self.decoder_norm(q)
        per_frame = qn[:, :, None] + te[None, None]                               # [B, K, T, C]
        if traj is not None:
            per_frame = self.traj_mln(per_frame, traj[:, None].expand(-1, per_frame.shape[1], -1, -1))
        m = self.mask_embed(per_frame)
        geo = self.geometry_embed(per_frame)
        centre_n = torch.sigmoid(geo[..., :3] + ref)
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        centre_m = centre_n * (hi - lo) + lo
        scale = self.init_scale * torch.exp(geo[..., 3:].clamp(-3.0, 3.0))
        pred = dict(cls=self.class_embed(qn), m=m, centre_n=centre_n, centre_m=centre_m, scale=scale)
        with torch.no_grad():  # attention mask: anchors outside the query's predicted mask
            logits = (torch.einsum('bktc,btac->bkta', m, anchor_emb)
                      + gaussian_term(anchor_xyz[:, None], centre_m, scale)).flatten(2)
            attn = logits.sigmoid() < 0.5
            attn[attn.all(-1)] = False                                            # empty-mask guard
        return pred, attn.repeat_interleave(self.num_heads, dim=0)

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Instance losses. voxel_semantics / voxel_instances: [T*B, X, Y, Z], frame-major."""
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        B = feats.shape[0]
        preds = self._decode(feats, pts_n, sem_p, pts_m, steps)
        n_frame = max(self.num_points // T, 1)
        n_cand = int(self.oversample_ratio * n_frame)
        lo, hi = self.pc_range[:3], self.pc_range[3:]

        # targets and sample points, once per sample (they do not depend on the stage)
        samples = []
        for b in range(B):
            frames, gt_class = [], {}
            for t in range(T):
                points, embed = self._frame_points(feats, pts_n, sem_p, pts_m, b, t)
                if len(points) == 0:
                    continue
                ids, valid, id_class, id_centre = point_targets(
                    points, voxel_semantics[t * B + b], voxel_instances[t * B + b], self.pc_range,
                    self.max_target_dist)
                if self.far_negatives:
                    ids = torch.where(valid, ids, torch.zeros_like(ids))
                pool = torch.ones_like(valid) if self.far_negatives else valid
                idx_m, idx_c = sample_valid(pool, n_frame), sample_valid(pool, n_cand)
                if idx_m is None:
                    continue
                present = ids[valid].unique()
                gt_class.update({i: id_class[i] for i in present.tolist() if i > 0})
                frames.append(dict(
                    t=t, tgt_m=ids[idx_m], tgt_c=ids[idx_c], xyz_m=points[idx_m], xyz_c=points[idx_c],
                    emb_m=embed(idx_m), emb_c=embed(idx_c),
                    centres={i: (c - lo) / (hi - lo) for i, c in id_centre.items()}))
            gt_ids = sorted(gt_class)
            for f in frames:  # normalised GT centre per frame, where the instance has voxels
                f['present'] = torch.tensor([i in f['centres'] for i in gt_ids], dtype=torch.bool,
                                            device=feats.device)
                f['gt_centre'] = torch.stack([f['centres'].get(i, lo.new_zeros(3)) for i in gt_ids]) \
                    if gt_ids else lo.new_zeros(0, 3)
            samples.append(dict(
                frames=frames,
                gt_ids=torch.tensor(gt_ids, dtype=torch.long, device=feats.device),
                gt_cls=torch.tensor([gt_class[i] - 1 for i in gt_ids], dtype=torch.long, device=feats.device)))
        num_masks = max(sum(len(s['gt_ids']) for s in samples), 1)

        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0
        losses = {}
        for stage, pred in enumerate(preds):
            parts = self._stage_loss(pred, samples, num_masks, n_frame)
            prefix = '' if stage == len(preds) - 1 else f'd{stage}.'
            for name, weight, value in zip(('cls', 'mask', 'dice', 'centre'),
                                           (self.class_weight, self.mask_weight, self.dice_weight,
                                            self.centre_weight), parts):
                losses[f'{prefix}loss_inst_{name}'] = ramp * weight * value
        return losses

    def _stage_loss(self, pred, samples, num_masks, n_frame):
        cls, m, centre_n, centre_m, scale = (pred[k] for k in ('cls', 'm', 'centre_n', 'centre_m', 'scale'))
        zero = cls.sum() * 0
        l_cls, l_mask, l_dice, l_centre = 0.0, zero, zero, zero
        for b, s in enumerate(samples):
            target = torch.full((self.num_queries,), self.num_classes, dtype=torch.long, device=cls.device)
            if len(s['gt_ids']) and s['frames']:
                frames, ts = s['frames'], [f['t'] for f in s['frames']]
                logits = torch.cat([self._mask_logits(m[b, :, f['t']], f['emb_m'], centre_m[b, :, f['t']],
                                                      scale[b, :, f['t']], f['xyz_m']) for f in frames], dim=1)
                masks = torch.cat([(f['tgt_m'][None] == s['gt_ids'][:, None]) for f in frames], dim=1)
                # centre cost: mean L1 (normalised) over the frames where the instance has voxels
                with torch.no_grad():
                    dist = torch.stack([torch.cdist(centre_n[b, :, f['t']], f['gt_centre'], p=1) / 3
                                        for f in frames])                                # [T', K, G]
                    present = torch.stack([f['present'] for f in frames]).float()      # [T', G]
                    centre_cost = (dist * present[:, None]).sum(0) / present.sum(0).clamp(min=1)
                q_idx, g_idx = hungarian_match(cls[b], logits, s['gt_cls'], masks.float(), self.class_weight,
                                               self.mask_weight, self.dice_weight,
                                               extra_cost=self.centre_weight * centre_cost)
                target[q_idx] = s['gt_cls'][g_idx]
                # mask losses at importance-sampled points over the tube
                tgt_c = torch.stack([f['tgt_c'] for f in frames])                       # [T', n_cand]
                cand = torch.stack([self._mask_logits(m[b, q_idx, f['t']], f['emb_c'], centre_m[b, q_idx, f['t']],
                                                      scale[b, q_idx, f['t']], f['xyz_c']) for f in frames], dim=1)
                idx = importance_indices(cand, n_frame, self.importance_ratio)
                point_logits = cand.gather(-1, idx).flatten(1)
                point_tgt = (tgt_c[None].expand(len(q_idx), -1, -1).gather(-1, idx)
                             == s['gt_ids'][g_idx][:, None, None]).float().flatten(1)
                l_mask = l_mask + sigmoid_ce_loss(point_logits, point_tgt).sum() / num_masks
                l_dice = l_dice + dice_loss(point_logits, point_tgt).sum() / num_masks
                # centre loss: L1 (normalised) to the matched instance's voxel centroid per frame
                pres = present[:, g_idx]                                                # [T', M]
                err = torch.stack([(centre_n[b, q_idx, t] - f['gt_centre'][g_idx]).abs().mean(-1)
                                   for t, f in zip(ts, frames)])                         # [T', M]
                l_centre = l_centre + ((err * pres).sum(0) / pres.sum(0).clamp(min=1)).sum() / num_masks
            l_cls = l_cls + F.cross_entropy(cls[b].float(), target, weight=self.empty_weight)
        return l_cls / len(samples), l_mask, l_dice, l_centre

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, outs, results, steps, ctr_dist_thr=3.0, sem_score_thr=0.5):
        """Add instance IDs to SparseWorldHead.get_occ's results (one dict per frame, B = 1):
        inst_pred (ID per occupied voxel, 0 = none) and inst_scores ({ID: confidence}).
        With merge='query' a confident query also sets the class of the voxels it claims."""
        cfg = self.test_cfg
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        pred = self._decode(feats, pts_n, sem_p, pts_m, steps)[-1]
        scores, labels, kept = self._select_queries(pred)
        point_query, mask_probs, ok_points, refused, frame_points = [], [], [], [], []
        for t in range(T):
            points, emb, ok, sem_cls = self._predict_points(feats, pts_n, sem_p, pts_m, results, t, ctr_dist_thr,
                                                            sem_score_thr)
            frame_points.append(points)
            probs = self._mask_logits(pred['m'][0, kept, t], emb, pred['centre_m'][0, kept, t],
                                      pred['scale'][0, kept, t], points).sigmoid()                 # [Kk, N]
            probs = self._gate_probs(probs, pred, kept, t)
            if len(kept):
                best = (scores[kept, None] * probs).argmax(0)
                accepted = probs.gather(0, best[None])[0] >= cfg['mask_thr']
                claimed = accepted
                if cfg['merge'] == 'semantic':
                    claimed = accepted & (sem_cls >= 1) & (sem_cls <= self.num_classes)
                q = torch.where(claimed & ok, best, torch.full_like(best, -1))
            else:
                accepted = torch.ones_like(ok)
                q = torch.full((len(points),), -1, dtype=torch.long, device=feats.device)
            point_query.append(q)
            mask_probs.append(probs)
            ok_points.append(ok)
            refused.append(ok & ~accepted)

        # drop queries that keep too little of their own mask after the argmax (Mask2Former)
        inst_scores = {}
        for k in range(len(kept)):
            orig = sum(int(((p[k] >= cfg['mask_thr']) & ok).sum()) for p, ok in zip(mask_probs, ok_points))
            final = [q == k for q in point_query]
            area = sum(int(f.sum()) for f in final)
            if area == 0 or area < cfg['overlap_thr'] * orig:
                for q, f in zip(point_query, final):
                    q[f] = -1
                continue
            mask_score = sum(float(p[k][f].sum()) for p, f in zip(mask_probs, final)) / area
            inst_scores[int(kept[k]) + 1] = float(scores[kept[k]]) * mask_score

        query_class = (labels[kept] + 1).tolist()                                     # Occ3D class per kept query
        for t in range(T):
            veto = refused[t] if cfg['veto_refused'] else None
            self._vote(results[t], frame_points[t], point_query[t], ok_points[t], kept, query_class, veto)
            results[t]['inst_scores'] = inst_scores
        return results

    def _frame_points(self, feats, pts_n, sem_p, pts_m, b, t):
        """Training: the points the masks cover in frame t of sample b (metres, [N, 3]) and a function giving the
        embeddings of points by index: the trunk's points (VoxelMaskHead: the refined voxels)."""
        return pts_m[b, t].flatten(0, 1), lambda idx: self._point_embed(feats[b, t], pts_n[b, t], sem_p[b, t], idx)

    def _predict_points(self, feats, pts_n, sem_p, pts_m, results, t, ctr_dist_thr, sem_score_thr):
        """Inference, frame t (B = 1): the points (metres [N, 3]), their embeddings [N, C], which of them may vote
        [N] and their semantic class [N]: the trunk's points, filtered as SparseWorldHead.get_occ filters them."""
        A, P = pts_n.shape[2:4]
        centres = pts_m[0, t].mean(1, keepdim=True)
        ok = ((pts_m[0, t] - centres).norm(dim=-1) < ctr_dist_thr) & (sem_p[0, t] > sem_score_thr).any(-1)
        emb = self._point_embed(feats[0, t], pts_n[0, t], sem_p[0, t], torch.arange(A * P, device=feats.device))
        return pts_m[0, t].flatten(0, 1), emb, ok.flatten(), sem_p[0, t].flatten(0, 1).argmax(-1)

    def _select_queries(self, pred):
        """Each query's score and class label [K], and the kept queries (B = 1): a thing class above score_thr
        (TrackOccHead: its tracks and new objects instead)."""
        scores, labels = pred['cls'][0].softmax(-1).max(-1)
        kept = ((labels < self.num_classes) & (scores > self.test_cfg['score_thr'])).nonzero().squeeze(1)
        return scores, labels, kept

    def _gate_probs(self, probs, pred, kept, t):
        """Mask probabilities [Kk, A*P] of the kept queries in frame t, which subclasses may limit
        (TwoLevelTokens: to the queries' own anchors)."""
        return probs

    def _vote(self, result, points, point_query, ok, kept, query_class, veto=None):
        """Voxel IDs from the points' queries: the most frequent ID among the claimed points in
        each voxel (with merge='query' they must be at least half of the voxel's kept points);
        voxels added by the trunk's padding take a neighbour's ID, except voxels where at least half
        of the kept points are vetoed [N] (refused by their owner, AnchorPrototypes' point gate)."""
        cfg = self.test_cfg
        grid = torch.round((self.pc_range[3:] - self.pc_range[:3]) / self.voxel_size).long()
        vox = torch.floor((points - self.pc_range[:3]) / self.voxel_size).long()
        inside = ((vox >= 0) & (vox < grid)).all(-1) & ok
        lin = (vox[:, 0] * grid[1] + vox[:, 1]) * grid[2] + vox[:, 2]
        ids = torch.zeros_like(point_query)
        if len(kept):
            ids = torch.where(point_query >= 0, kept[point_query.clamp(min=0)] + 1, ids)
        id_grid = torch.zeros(int(grid.prod()), dtype=torch.long, device=points.device)
        # IDs are kept query indices + 1; TrackOccHead's frames can hold more queries than num_queries
        n_ids = max(self.num_queries, int(kept.max()) + 1 if len(kept) else 0) + 1
        sel = inside & (ids > 0)
        if sel.any():
            keys, counts = torch.unique(lin[sel] * n_ids + ids[sel], return_counts=True)
            v, i = torch.div(keys, n_ids, rounding_mode='floor'), keys % n_ids
            order = torch.argsort(v * (counts.max() + 1) + counts)    # by voxel, then by count
            v, i, counts = v[order], i[order], counts[order]
            last = torch.ones_like(v, dtype=torch.bool)               # the highest count of each voxel
            last[:-1] = v[1:] != v[:-1]
            id_grid[v[last]] = i[last]
            if cfg['merge'] == 'query':                                # claimed points must be >= half the voxel
                total = torch.bincount(lin[inside], minlength=int(grid.prod()))
                best_count = torch.zeros_like(id_grid)
                best_count[v[last]] = counts[last]
                id_grid[2 * best_count < total] = 0
        id_grid = id_grid.view(*grid.tolist())
        filled = F.max_pool3d(id_grid[None, None].float(), 3, stride=1, padding=1)[0, 0].long()
        loc = torch.as_tensor(result['occ_loc'], device=points.device).long()
        sem = torch.as_tensor(result['sem_pred'], device=points.device).long()
        inst = id_grid[loc[:, 0], loc[:, 1], loc[:, 2]]
        thing = (sem >= 1) & (sem <= self.num_classes)
        hole = (inst == 0) & thing
        if veto is not None and veto.any():
            n = int(grid.prod())
            refused = torch.bincount(lin[inside & veto], minlength=n)
            total = torch.bincount(lin[inside], minlength=n)
            no_fill = ((2 * refused >= total) & (total > 0)).view(*grid.tolist())
            hole &= ~no_fill[loc[:, 0], loc[:, 1], loc[:, 2]]
        if cfg['fill_holes']:
            inst[hole] = filled[loc[hole, 0], loc[hole, 1], loc[hole, 2]]
        if cfg['merge'] == 'query' and len(kept):
            cls_of_id = torch.zeros(n_ids, dtype=torch.long, device=points.device)
            cls_of_id[kept + 1] = torch.as_tensor(query_class, device=points.device)
            has = inst > 0
            sem[has] = cls_of_id[inst[has]]
        else:
            inst[~thing] = 0
        result['inst_pred'] = inst.cpu().numpy().astype(np.uint16)
        result['sem_pred'] = sem.cpu().numpy().astype(result['sem_pred'].dtype)
