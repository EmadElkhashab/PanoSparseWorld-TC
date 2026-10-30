"""Instance tokens with masks in two levels (docs/panoptic_plan.md, 19 Oct): first over the
frame's anchors, then over the points of the anchors a token selects.

On the frozen trunk an object's points lie in about 5 anchors per frame, and 93% of those anchors'
points are not on it, while the 8 anchors with the largest share of an object hold 99% of its
points (tools/panoptic/check_anchor_purity.py --two-level). So each token predicts, per frame,
- an anchor mask: which anchors hold any of its object's points, over all anchors and supervised
  on all of them. It replaces InstanceTokens' unsupervised anchor logits as the next step's
  attention mask, and limits the point mask: a point can join a token only through one of the
  token's top anchors;
- a point mask (InstanceTokens' formula), supervised on every point of the token's top anchors,
  its object's own anchors first, instead of on a few thousand points sampled over the frame.
Matching adds the anchor masks and the point masks over each object's own anchors to the class
and centre costs. Everything else (tokens, steps, gates, inference) is InstanceTokens'.
"""
import torch
import torch.nn.functional as F
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment

from .instance_tokens import InstanceTokens
from .matcher import batch_dice_cost, batch_sigmoid_ce_cost
from .targets import point_targets
from .tube_head import gaussian_term, mlp, sine_encoding


def anchor_counts(ids, gt_ids, num_anchors):
    """Points of each object in each anchor: ids [A*P] (0 = none), gt_ids [G] -> [G, A]."""
    return (ids.view(num_anchors, -1)[None] == gt_ids[:, None, None]).sum(-1)


def anchor_gaussian(centres, spread, centre, scale):
    """-1/2 sum((x - c)^2 / (s^2 + sigma^2)) between anchors (centres, spreads [..., A, 3], m) and
    token centres / sizes [..., 3]: the token's Gaussian widened by each anchor's own spread."""
    var = scale[..., None, :] ** 2 + spread ** 2
    return -0.5 * ((centres - centre[..., None, :]) ** 2 / var).sum(-1)


def masked_bce_dice(logits, targets, weights):
    """BCE (mean over the weighted points) and Dice per mask of logits, targets, weights [M, N] -> [M], [M]."""
    bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction='none') * weights).sum(-1) \
        / weights.sum(-1).clamp(min=1)
    probs = logits.sigmoid() * weights
    dice = 1 - (2 * (probs * targets).sum(-1) + 1) / (probs.sum(-1) + (targets * weights).sum(-1) + 1)
    return bce, dice


@HEADS.register_module()
class TwoLevelTokens(InstanceTokens):
    def __init__(self, top_anchors=16, anchor_thr=0.5, anchor_mask_weight=5.0, anchor_dice_weight=5.0,
                 num_sem_classes=17, **kwargs):
        super().__init__(num_sem_classes=num_sem_classes, **kwargs)
        C, pe_dims = self.embed_dims, 3 + 6 * self.num_freqs
        self.top_anchors, self.anchor_thr = top_anchors, anchor_thr
        self.anchor_mask_weight, self.anchor_dice_weight = anchor_mask_weight, anchor_dice_weight
        # an anchor: its feature, centre, mean class scores and the log spread of its points (m)
        self.anchor_embed = mlp([C + pe_dims + num_sem_classes + 3, C, C])
        self.anchor_mask_embed = mlp([C] * 3)

    def step(self, i, tokens, query_feat, query_points, cls_score, num_frames):
        """InstanceTokens' step, plus the anchor mask [B, K, T, A] in this step's prediction, which
        becomes the next step's attention mask."""
        tokens, update = super().step(i, tokens, query_feat, query_points, cls_score, num_frames)
        T = num_frames
        feats, pts_n, sem_p, pts_m = self._inputs(
            dict(query_feat=query_feat, all_refine_pts=[query_points], all_cls_scores=[cls_score]), T)
        B, K = feats.shape[0], self.num_queries
        qn = self.decoder_norm(tokens).reshape(T, B, K, -1).permute(1, 2, 0, 3)          # [B, K, T, C]
        pred = self._preds[-1]
        spread = pts_m.std(3, unbiased=False)  # [B, T, A, 3]; the trunk's first layer has 1 point per anchor
        emb = self.anchor_embed(torch.cat([feats, sine_encoding(pts_n.mean(3), self.num_freqs), sem_p.mean(3),
                                           torch.log(spread + 0.1)], dim=-1))             # [B, T, A, C]
        pred['anchor'] = (torch.einsum('bktc,btac->bkta', self.anchor_mask_embed(qn), emb)
                          + anchor_gaussian(pts_m.mean(3)[:, None], spread[:, None], pred['centre_m'], pred['scale']))
        with torch.no_grad():
            attn = (pred['anchor'].sigmoid() < self.anchor_thr).permute(2, 0, 1, 3).flatten(0, 1)  # [T*B, K, A]
            attn[attn.all(-1)] = False                                                    # empty-mask guard
            self._attn = attn.repeat_interleave(self.num_heads, dim=0)
        return tokens, update

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Losses of every step's predictions (call after the trunk's forward). voxel_semantics /
        voxel_instances: [T*B, X, Y, Z], frame-major."""
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        B, A, P = feats.shape[0], pts_n.shape[2], pts_n.shape[3]
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        samples = []
        for b in range(B):
            frames, gt_class = [], {}
            for t in range(T):
                ids, valid, id_class, id_centre = point_targets(
                    pts_m[b, t].flatten(0, 1), voxel_semantics[t * B + b], voxel_instances[t * B + b],
                    self.pc_range, self.max_target_dist)
                ids = torch.where(valid, ids, torch.zeros_like(ids))     # points far from every voxel count for none
                gt_class.update({i: id_class[i] for i in ids.unique().tolist() if i > 0})
                frames.append(dict(ids=ids, valid=valid, centres={i: (c - lo) / (hi - lo) for i, c in id_centre.items()}))
            gt_ids = sorted(gt_class)
            g = torch.tensor(gt_ids, dtype=torch.long, device=feats.device)
            emb = self.point_embed(torch.cat([feats[b][:, :, None].expand(-1, -1, P, -1),
                                              sine_encoding(pts_n[b], self.num_freqs), sem_p[b]], dim=-1))
            samples.append(dict(
                gt_ids=g,
                gt_cls=torch.tensor([gt_class[i] - 1 for i in gt_ids], dtype=torch.long, device=feats.device),
                ids=torch.stack([f['ids'] for f in frames]),                                  # [T, A*P]
                valid=torch.stack([torch.ones_like(f['valid']) if self.far_negatives else f['valid']
                                   for f in frames]).float(),                                     # [T, A*P]
                counts=torch.stack([anchor_counts(f['ids'], g, A) for f in frames], 1),       # [G, T, A]
                present=torch.tensor([[i in f['centres'] for i in gt_ids] for f in frames], dtype=torch.bool,
                                     device=feats.device).view(T, len(gt_ids)),               # [T, G]
                gt_centre=torch.stack([torch.stack([f['centres'].get(i, lo.new_zeros(3)) for i in gt_ids])
                                       if gt_ids else lo.new_zeros(0, 3) for f in frames]),   # [T, G, 3]
                emb=emb.flatten(1, 2),                                                        # [T, A*P, C]
                xyz=pts_m[b].flatten(1, 2)))                                                  # [T, A*P, 3]
        num_masks = max(sum(len(s['gt_ids']) for s in samples), 1)

        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0
        names = ('cls', 'amask', 'adice', 'mask', 'dice', 'centre')
        weights = (self.class_weight, self.anchor_mask_weight, self.anchor_dice_weight, self.mask_weight,
                   self.dice_weight, self.centre_weight)
        losses = {}
        for stage, pred in enumerate(self._preds):
            prefix = '' if stage == len(self._preds) - 1 else f'd{stage}.'
            for name, weight, value in zip(names, weights, self._stage_loss(pred, samples, num_masks)):
                losses[f'{prefix}loss_inst_{name}'] = ramp * weight * value
        return losses

    def _stage_loss(self, pred, samples, num_masks):
        cls, m, centre_n, centre_m, scale, anchor = (
            pred[k] for k in ('cls', 'm', 'centre_n', 'centre_m', 'scale', 'anchor'))
        zero = cls.sum() * 0
        l_cls, l_amask, l_adice, l_mask, l_dice, l_centre = 0.0, zero, zero, zero, zero, zero
        for b, s in enumerate(samples):
            target = torch.full((self.num_queries,), self.num_classes, dtype=torch.long, device=cls.device)
            if len(s['gt_ids']):
                a_logits = anchor[b].flatten(1).float()                                     # [K, T*A]
                a_tgt = (s['counts'] > 0).float().flatten(1)                                # [G, T*A]
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):  # costs reach 1e6: no fp16 products
                    dist = torch.cdist(centre_n[b].transpose(0, 1).float(), s['gt_centre'], p=1) / 3  # [T, K, G]
                    present = s['present'].float()                                         # [T, G]
                    centre_cost = (dist * present[:, None]).sum(0) / present.sum(0).clamp(min=1)
                    cost = (self.class_weight * -cls[b].float().softmax(-1)[:, s['gt_cls']]
                            + self.anchor_mask_weight * batch_sigmoid_ce_cost(a_logits, a_tgt)
                            + self.anchor_dice_weight * batch_dice_cost(a_logits, a_tgt)
                            + self._local_point_cost(m[b], centre_m[b], scale[b], s)
                            + self.centre_weight * centre_cost)
                    q_idx, g_idx = linear_sum_assignment(torch.nan_to_num(cost, nan=1e6).cpu().numpy())
                q_idx = torch.as_tensor(q_idx, dtype=torch.long, device=cls.device)
                g_idx = torch.as_tensor(g_idx, dtype=torch.long, device=cls.device)
                target[q_idx] = s['gt_cls'][g_idx]
                # anchor masks over the whole tube
                bce, dice = masked_bce_dice(a_logits[q_idx], a_tgt[g_idx], torch.ones_like(a_tgt[g_idx]))
                l_amask, l_adice = l_amask + bce.sum() / num_masks, l_adice + dice.sum() / num_masks
                # point masks over every point of the tokens' top anchors
                bce, dice = masked_bce_dice(*self._point_masks(m[b, q_idx], centre_m[b, q_idx], scale[b, q_idx],
                                                               anchor[b, q_idx], s, g_idx))
                l_mask, l_dice = l_mask + bce.sum() / num_masks, l_dice + dice.sum() / num_masks
                # centre: L1 (normalised) to the matched object's voxel centroid, where it has voxels
                pres = s['present'][:, g_idx].float()                                       # [T, M]
                err = (centre_n[b, q_idx].transpose(0, 1) - s['gt_centre'][:, g_idx]).abs().mean(-1)
                l_centre = l_centre + ((err * pres).sum(0) / pres.sum(0).clamp(min=1)).sum() / num_masks
            l_cls = l_cls + F.cross_entropy(cls[b].float(), target, weight=self.empty_weight)
        return l_cls / len(samples), l_amask, l_adice, l_mask, l_dice, l_centre

    @torch.no_grad()
    def _local_point_cost(self, m, centre_m, scale, s):
        """Point-mask cost [K, G] of every token (m [K, T, C], centre_m / scale [K, T, 3]) against
        every object, over the valid points of the object's own anchors in all frames: masked_bce_dice
        per object, as three products over the points of the anchors that hold any object."""
        T, A = s['counts'].shape[1:]
        P = s['ids'].shape[1] // A
        own = s['counts'] > 0                                                               # [G, T, A]
        pts = own.any(0).repeat_interleave(P, dim=1)                                        # [T, A*P]
        with torch.cuda.amp.autocast(enabled=False):
            logits = torch.cat([self._mask_logits(m[:, t].float(), s['emb'][t][pts[t]].float(), centre_m[:, t].float(),
                                                  scale[:, t].float(), s['xyz'][t][pts[t]].float())
                                for t in range(T)], 1)                                      # [K, N]
            o = own.repeat_interleave(P, dim=2).flatten(1)[:, pts.flatten()].float() * s['valid'][pts][None]  # [G, N]
            y = (s['ids'][pts][None] == s['gt_ids'][:, None]).float() * o                   # [G, N]
            bce = (F.softplus(-logits) @ y.T + F.softplus(logits) @ (o - y).T) / o.sum(1).clamp(min=1)
            probs = logits.sigmoid()
            dice = 1 - (2 * probs @ y.T + 1) / (probs @ o.T + y.sum(1) + 1)
        return self.mask_weight * bce + self.dice_weight * dice

    def _point_masks(self, m, centre_m, scale, anchor, s, g_idx):
        """Point-mask logits, targets and weights [M, T * top * P] of the matched tokens (m [M, T, C],
        centre_m / scale [M, T, 3], anchor logits [M, T, A]) over their top anchors in each frame:
        the anchors that hold their object's points first, most points first, then their own
        highest-scoring anchors."""
        T, A = anchor.shape[1:]
        P = s['ids'].shape[1] // A
        counts = s['counts'][g_idx]                                                         # [M, T, A]
        key = torch.where(counts > 0, 2 + counts.float() / P, anchor.detach().float().sigmoid())
        top = key.topk(min(self.top_anchors, A), dim=-1).indices                            # [M, T, top]
        idx = (top[..., None] * P + torch.arange(P, device=top.device)).flatten(2)          # [M, T, top*P]
        logits, tgt, w = [], [], []
        for t in range(T):
            i_t = idx[:, t]
            # every point's logit, then the top anchors' points: the matmul keeps no copy of the gathered embeddings
            logits.append((m[:, t].float() @ s['emb'][t].float().T).gather(1, i_t)
                          + gaussian_term(s['xyz'][t][i_t], centre_m[:, t].float(), scale[:, t].float()))
            tgt.append((s['ids'][t][i_t] == s['gt_ids'][g_idx][:, None]).float())
            w.append(s['valid'][t][i_t])
        return torch.cat(logits, 1), torch.cat(tgt, 1), torch.cat(w, 1)

    # ------------------------------------------------------------------ inference
    def _gate_probs(self, probs, pred, kept, t):
        """A point can join a token only through one of the token's top anchors whose anchor mask
        passes anchor_thr. probs [Kk, A*P] of the kept tokens in frame t. test_cfg may turn the
        gate off (anchor_gate=False) or change its threshold (anchor_gate_thr) and its number of
        anchors (anchor_gate_top) without touching the attention masks the model was trained with."""
        cfg = self.test_cfg
        if not cfg.get('anchor_gate', True):
            return probs
        a = pred['anchor'][0, kept, t]                                                     # [Kk, A]
        top = a.topk(min(cfg.get('anchor_gate_top', self.top_anchors), a.shape[1]), dim=1).indices
        sel = (torch.zeros_like(a, dtype=torch.bool).scatter_(1, top, True)
               & (a.sigmoid() >= cfg.get('anchor_gate_thr', self.anchor_thr)))
        return probs * sel.repeat_interleave(probs.shape[1] // a.shape[1], dim=1)
