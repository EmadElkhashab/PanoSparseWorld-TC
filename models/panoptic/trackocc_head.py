"""TrackOcc's track queries on the forecast frames (A8, docs/panoptic_plan.md, 24 Oct).

TrackOcc (Chen et al., ICRA 2025, arXiv 2503.08471) tracks panoptic occupancy with 4D panoptic queries:
emerging queries find new objects in each frame, every emerging query that finds a thing becomes a track
query, and a query propagation module carries each track into the next frame with its identity. Here the
frames are one sample's forecast frames (0 / 1 / 2 / 3 s). Each frame is decoded alone, as the per-frame
queries do (A1: more objects found per frame than the tube head, but 6.6% of the IDs switched), by the tube
head's decoder over that frame's anchors; a track's ID holds by construction, as a tube query's does.

Propagation t -> t+1: the track's reference point (its decoded centre) moves by the planned ego motion
between the frames (fut2cur) plus a predicted displacement, the object's own motion; its embedding passes an
MLN conditioned on that ego motion and a residual FFN.

Training: frame 0's emerging queries are Hungarian-matched; the matched ones become tracks that keep their
object in every later frame (no object where it has no points), and unmatched ones that would be born at
inference (thing score above born_thr, at most fp_track_max) become false-positive tracks with no object
(MOTR). In frames >= 1 a smaller set of emerging queries is matched to the objects no track holds. The
localization-aware loss is an L1 between each track's propagated reference and its object's centroid, beside
the decoder's centre loss. Inference: emerging queries above born_thr start tracks (in frames >= 1 only if their
mask overlaps every track's by less than dup_iou); a track keeps its ID and is output in every frame where it
scores above alive_thr.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS

from ..utils import MLN
from .losses import dice_loss, importance_indices, sample_valid, sigmoid_ce_loss
from .matcher import hungarian_match
from .perframe_head import frame_outputs
from .targets import point_targets
from .tube_head import TubeQueryHead, mlp


class QueryPropagation(nn.Module):
    """Track queries of frame t -> frame t+1: q [M, C], ref [M, 3] in metres in frame t's ego frame,
    rel [4, 4] from frame t's ego frame to frame t+1's."""

    def __init__(self, dims, ffn_dims, max_shift=20.0):
        super().__init__()
        self.mln = MLN(16, dims)
        self.ffn = nn.Sequential(nn.Linear(dims, ffn_dims), nn.ReLU(inplace=True), nn.Linear(ffn_dims, dims))
        self.norm = nn.LayerNorm(dims)
        self.motion = mlp([dims, dims, 3])
        nn.init.zeros_(self.motion[-1].weight)       # at the start a track moves with the ego plan only
        nn.init.zeros_(self.motion[-1].bias)
        self.max_shift = max_shift

    def forward(self, q, ref, rel):
        q = self.mln(q, rel.flatten()[None].expand(len(q), -1))
        q = self.norm(q + self.ffn(q))
        moved = ref @ rel[:3, :3].T + rel[:3, 3]
        return q, moved + self.max_shift * torch.tanh(self.motion(q) / self.max_shift)


@HEADS.register_module()
class TrackOccHead(TubeQueryHead):
    def __init__(self, num_emerging=64, fp_track_max=20, ref_weight=None, **kwargs):
        super().__init__(**kwargs)
        C = self.embed_dims
        # frame 0 uses the num_queries queries of the tube head; later frames a smaller set
        self.emerge_feat = nn.Embedding(num_emerging, C)
        self.emerge_pos = nn.Embedding(num_emerging, C)
        self.emerge_ref = nn.Parameter(torch.logit(torch.rand(num_emerging, 3) * 0.8 + 0.1))
        self.propagation = QueryPropagation(C, kwargs.get('ffn_dims', 2048))
        self.fp_track_max = fp_track_max
        self.ref_weight = self.centre_weight if ref_weight is None else ref_weight
        # born_needs_segment (25 Oct): a new object starts a track only if it keeps a segment after the frame's
        # voting; otherwise duplicates on one object both become tracks and trade the object between frames
        # (A8: 1.4% ID switches, against the tube head's 0.1%)
        for k, v in dict(born_thr=0.3, alive_thr=0.25, dup_iou=0.5, born_needs_segment=False).items():
            self.test_cfg.setdefault(k, v)
        self._frame_pred = self._frame_sel = None

    # ------------------------------------------------------------------ shared parts
    @staticmethod
    def _ego(outs, B, T, device):
        """fut2cur per sample and frame [B, T, 4, 4] (identity without a plan)."""
        if 'fut2cur' in outs:
            return torch.stack([m.float() for m in outs['fut2cur']], 1)
        return torch.eye(4, device=device).expand(B, T, 4, 4)

    def _frame(self, feats, pts_n, sem_p, pts_m, traj, b, t, step, tracks):
        """Decode frame t of sample b: the tracks (dict q [M, C], pos [M, C], ref [M, 3] in metres; or None)
        first, then this frame's emerging queries. Returns the predictions per stage and the queries' positions."""
        memory = self._memory(*(x[b:b + 1, t:t + 1] for x in (feats, pts_n, sem_p, pts_m)), [step])
        memory['traj'] = traj[b:b + 1, t:t + 1] if traj is not None else None
        if t == 0:
            q, pos, ref = self.query_feat.weight, self.query_pos.weight, self.ref_logits
        else:
            q, pos, ref = self.emerge_feat.weight, self.emerge_pos.weight, self.emerge_ref
        if tracks is not None and len(tracks['q']):
            lo, hi = self.pc_range[:3], self.pc_range[3:]
            track_ref = torch.logit(((tracks['ref'] - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4))
            q, pos, ref = (torch.cat(x) for x in ((tracks['q'], q), (tracks['pos'], pos), (track_ref, ref)))
        return self._run_decoder(q[None], pos[None], ref[None, :, None], memory), pos

    def _predict(self, q, te, anchor_emb, anchor_xyz, ref, traj=None):
        pred, attn = super()._predict(q, te, anchor_emb, anchor_xyz, ref, traj)
        pred['q'] = q  # the embeddings a track carries into the next frame
        return pred, attn

    def _propagate(self, pred, pos, keep, ids, rel):
        """The queries keep [M] of a decoded frame as the next frame's tracks, with their ids [M]."""
        q, ref = self.propagation(pred['q'][0, keep], pred['centre_m'][0, keep, 0].detach(), rel)
        return dict(q=q, pos=pos[keep], ref=ref, ids=ids)

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Instance losses, averaged over samples and frames. voxel_semantics / voxel_instances:
        [T*B, X, Y, Z], frame-major."""
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        traj, B = self._traj, feats.shape[0]
        ego = self._ego(outs, B, T, feats.device)
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0
        weights = (self.class_weight, self.mask_weight, self.dice_weight, self.centre_weight)
        losses = {}

        def add(name, value):
            losses[name] = losses.get(name, 0) + ramp * value / (B * T)

        for b in range(B):
            tracks = None
            for t in range(T):
                f, centres = self._frame_target(feats, pts_n, sem_p, pts_m, voxel_semantics[t * B + b],
                                                voxel_instances[t * B + b], b, t)
                preds, pos = self._frame(feats, pts_n, sem_p, pts_m, traj, b, t, steps[t], tracks)
                held = tracks['ids'] if tracks is not None else torch.zeros(0, dtype=torch.long, device=feats.device)
                num_masks = max(len(f['gt_ids']) if f is not None else 0, 1)
                for stage, pred in enumerate(preds):
                    parts, new = self._frame_loss(pred, held, f, num_masks)
                    prefix = '' if stage == len(preds) - 1 else f'd{stage}.'
                    for name, w, v in zip(('cls', 'mask', 'dice', 'centre'), weights, parts):
                        add(f'{prefix}loss_inst_{name}', w * v)
                # localization-aware loss: each track's propagated reference against its object's centroid
                l_ref = preds[-1]['cls'].sum() * 0
                if tracks is not None:
                    rows = [(i, g) for i, g in enumerate(held.tolist()) if g in centres]
                    if rows:
                        i = torch.tensor([r[0] for r in rows], device=feats.device)
                        gt = torch.stack([(centres[g] - lo) / (hi - lo) for _, g in rows])
                        err = ((tracks['ref'][i] - lo) / (hi - lo) - gt).abs().mean(-1)
                        l_ref = err.sum() / num_masks
                add('loss_inst_ref', self.ref_weight * l_ref)
                if t < T - 1:
                    tracks = self._next_tracks(preds[-1], pos, held, new, torch.linalg.inv(ego[b, t + 1]) @ ego[b, t])
        return losses

    def _frame_target(self, feats, pts_n, sem_p, pts_m, sem, inst, b, t):
        """The point targets of frame t of sample b (None without a valid point) and every object's centroid."""
        points = pts_m[b, t].flatten(0, 1)
        ids, valid, id_class, id_centre = point_targets(points, sem, inst, self.pc_range, self.max_target_dist)
        if self.far_negatives:
            ids = torch.where(valid, ids, torch.zeros_like(ids))
        pool = torch.ones_like(valid) if self.far_negatives else valid
        n_cand = int(self.oversample_ratio * self.num_points)
        idx_m, idx_c = sample_valid(pool, self.num_points), sample_valid(pool, n_cand)
        if idx_m is None:
            return None, id_centre
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        gt_ids = [i for i in ids[valid].unique().tolist() if i > 0]
        embed = lambda idx: self._point_embed(feats[b, t], pts_n[b, t], sem_p[b, t], idx)
        dev = feats.device
        return dict(
            tgt_m=ids[idx_m], tgt_c=ids[idx_c], xyz_m=points[idx_m], xyz_c=points[idx_c],
            emb_m=embed(idx_m), emb_c=embed(idx_c),
            gt_ids=torch.tensor(gt_ids, dtype=torch.long, device=dev),
            gt_cls=torch.tensor([id_class[i] - 1 for i in gt_ids], dtype=torch.long, device=dev),
            gt_centre=torch.stack([(id_centre[i] - lo) / (hi - lo) for i in gt_ids]) if gt_ids
            else lo.new_zeros(0, 3)), id_centre

    @staticmethod
    def _assign(held, gt_ids):
        """Tracks holding an object present in the frame: (track index, GT column) pairs, and the GT columns
        no track holds, which the emerging queries compete for."""
        col = {g: j for j, g in enumerate(gt_ids.tolist())}
        pairs = [(i, col[g]) for i, g in enumerate(held.tolist()) if g in col]
        taken = {j for _, j in pairs}
        return pairs, [j for j in range(len(col)) if j not in taken]

    def _frame_loss(self, pred, held, f, num_masks):
        """Class, mask, Dice and centre losses of one stage of one frame. The first len(held) queries are
        tracks with their fixed objects (held: GT IDs, 0 = a false-positive track); the rest are emerging
        queries, Hungarian-matched to the objects no track holds. Also returns the emerging matches
        (query indices, GT IDs)."""
        cls = pred['cls'][0].float()
        m, centre_n, centre_m, scale = (pred[k][0, :, 0] for k in ('m', 'centre_n', 'centre_m', 'scale'))
        K, M, dev = len(cls), len(held), cls.device
        target = torch.full((K,), self.num_classes, dtype=torch.long, device=dev)
        zero = cls.sum() * 0
        l_mask = l_dice = l_centre = zero
        new_q = new_g = torch.zeros(0, dtype=torch.long, device=dev)
        if f is not None and len(f['gt_ids']):
            pairs, free = self._assign(held, f['gt_ids'])
            q_idx = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=dev)
            g_idx = torch.tensor([j for _, j in pairs], dtype=torch.long, device=dev)
            if free and K > M:
                free = torch.tensor(free, dtype=torch.long, device=dev)
                logits = self._mask_logits(m[M:], f['emb_m'], centre_m[M:], scale[M:], f['xyz_m'])
                masks = (f['tgt_m'][None] == f['gt_ids'][free][:, None]).float()
                with torch.no_grad():
                    centre_cost = torch.cdist(centre_n[M:], f['gt_centre'][free], p=1) / 3
                eq, eg = hungarian_match(cls[M:], logits, f['gt_cls'][free], masks, self.class_weight,
                                         self.mask_weight, self.dice_weight, extra_cost=self.centre_weight * centre_cost)
                new_q, new_g = eq + M, f['gt_ids'][free[eg]]
                q_idx, g_idx = torch.cat([q_idx, eq + M]), torch.cat([g_idx, free[eg]])
            if len(q_idx):
                target[q_idx] = f['gt_cls'][g_idx]
                cand = self._mask_logits(m[q_idx], f['emb_c'], centre_m[q_idx], scale[q_idx], f['xyz_c'])[:, None]
                idx = importance_indices(cand, self.num_points, self.importance_ratio)
                point_logits = cand.gather(-1, idx).flatten(1)
                point_tgt = (f['tgt_c'][None, None].expand(len(q_idx), 1, -1).gather(-1, idx)
                             == f['gt_ids'][g_idx][:, None, None]).float().flatten(1)
                l_mask = sigmoid_ce_loss(point_logits, point_tgt).sum() / num_masks
                l_dice = dice_loss(point_logits, point_tgt).sum() / num_masks
                l_centre = (centre_n[q_idx] - f['gt_centre'][g_idx]).abs().mean(-1).sum() / num_masks
        l_cls = F.cross_entropy(cls, target, weight=self.empty_weight)
        return (l_cls, l_mask, l_dice, l_centre), (new_q, new_g)

    def _next_tracks(self, pred, pos, held, new, rel):
        """Training: every track goes on; the matched emerging queries become tracks of their objects; the
        unmatched emerging queries that inference would start (thing score above born_thr, the
        fp_track_max highest) become false-positive tracks (ID 0)."""
        new_q, new_g = new
        M, dev = len(held), held.device
        with torch.no_grad():
            thing = pred['cls'][0, M:].softmax(-1)[:, :self.num_classes].max(-1)[0]
            thing[new_q - M] = -1
            order = thing.argsort(descending=True)[:self.fp_track_max]
            fp = order[thing[order] > self.test_cfg['born_thr']] + M
        keep = torch.cat([torch.arange(M, device=dev), new_q, fp])
        ids = torch.cat([held, new_g, torch.zeros_like(fp)])
        return self._propagate(pred, pos, keep, ids, rel)

    # ------------------------------------------------------------------ inference
    def predict(self, outs, results, steps, **kwargs):
        """Frame by frame (B = 1): the tracks and this frame's new objects through the tube head's per-frame
        decoding (voting, hole filling), then the query IDs replaced by the track IDs."""
        cfg = self.test_cfg
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        traj = self._traj
        ego = self._ego(outs, 1, T, feats.device)
        tracks, next_id, scores = None, 1, {}
        for t in range(T):
            preds, pos = self._frame(feats, pts_n, sem_p, pts_m, traj, 0, t, steps[t], tracks)
            pred = preds[-1]
            prob = pred['cls'][0].softmax(-1)
            thing, label = prob[:, :self.num_classes].max(-1)
            M = len(tracks['q']) if tracks is not None else 0
            ids = torch.zeros(len(prob), dtype=torch.long, device=feats.device)
            if M:
                ids[:M] = tracks['ids']
            born = (thing[M:] > cfg['born_thr']).nonzero().squeeze(1) + M
            if M and len(born):
                born = born[~self._duplicates(pred, born, M, feats, pts_n, sem_p, pts_m, t)]
            ids[born] = torch.arange(next_id, next_id + len(born), device=feats.device)
            next_id += len(born)
            alive = (thing[:M] > cfg['alive_thr']).nonzero().squeeze(1)
            self._frame_pred, self._frame_sel = pred, (thing, label, torch.cat([alive, born]))
            super().predict(frame_outputs(outs, t, T), results[t:t + 1], [steps[t]], **kwargs)
            self._frame_pred = self._frame_sel = None
            if cfg['born_needs_segment'] and len(born):   # inst_scores: the queries (index + 1) that kept a segment
                born = born[torch.tensor([int(j) + 1 in results[t]['inst_scores'] for j in born], device=born.device)]
            relabel = torch.cat([ids.new_zeros(1), ids]).cpu().numpy()   # query j + 1 -> its track ID
            results[t]['inst_pred'] = relabel[results[t]['inst_pred']].astype(np.uint16)
            for i, s in results[t]['inst_scores'].items():
                scores.setdefault(int(relabel[i]), []).append(s)
            if t < T - 1:
                keep = torch.cat([torch.arange(M, device=feats.device), born])
                tracks = self._propagate(pred, pos, keep, ids[keep], torch.linalg.inv(ego[0, t + 1]) @ ego[0, t])
        merged = {i: sum(s) / len(s) for i, s in scores.items()}  # one confidence per ID over the sequence
        for r in results:
            r['inst_scores'] = merged
        return results

    def _duplicates(self, pred, born, M, feats, pts_n, sem_p, pts_m, t):
        """Which new objects [len(born)] repeat a track: mask IoU of at least dup_iou with one of the M tracks."""
        A, P = pts_n.shape[2:4]
        emb = self._point_embed(feats[0, t], pts_n[0, t], sem_p[0, t], torch.arange(A * P, device=feats.device))
        sel = torch.cat([torch.arange(M, device=feats.device), born])
        masks = (self._mask_logits(pred['m'][0, sel, 0], emb, pred['centre_m'][0, sel, 0], pred['scale'][0, sel, 0],
                                   pts_m[0, t].flatten(0, 1)) > 0).float()
        inter = masks[M:] @ masks[:M].T
        union = masks[M:].sum(1)[:, None] + masks[:M].sum(1)[None] - inter
        return (inter / union.clamp(min=1) >= self.test_cfg['dup_iou']).any(1)

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        # the tube head's per-frame inference decodes the frame that predict() has already run
        assert self._frame_pred is not None, 'TrackOccHead decodes frame by frame in predict()'
        return [self._frame_pred]

    def _select_queries(self, pred):
        thing, label, kept = self._frame_sel
        return thing, label, kept
