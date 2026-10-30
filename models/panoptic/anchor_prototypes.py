"""Instance prototypes over single-class anchors (docs/panoptic_plan.md, 20 Oct).

The trunk gives every anchor one class and each of its points an occupancy logit (anchor_class), and
its class-aware Chamfer (sem_pull) gathers an anchor's points on voxels of its class. K prototypes per
frame (prototype k in every frame = one object's tube) run in the trunk's cycle as the instance tokens
do: after each trunk layer a global step over all frames' prototypes, a cross-attention to the anchors
each prototype owns (kMaX's k-means cross-attention: the anchors whose most similar prototype it is), a
step among the frame's prototypes and an FFN. Each prototype predicts a class, and per frame a centre
and a size; its similarity to an anchor is
    s(k, a) = t * cos(P q_k, E e_a) - 1/2 sum((c_a - mu_k)^2 / (s_k^2 + sigma_a^2)),
and every anchor belongs to whichever of the prototypes and a 'none' slot dominates its softmax.

Supervision, per step: Hungarian matching of prototypes to true objects on class, ownership and centre;
a cross-entropy per anchor over the prototypes and 'none', its targets the share of the anchor's points
on each matched object (the rest to 'none'); Dice per matched prototype; the centre. The instance pull
moves the final points of the anchors a matched prototype owns onto its object's voxels, and the
object's voxels pull the nearest of those points; an object whose prototype owns no anchor takes its
most similar one, so every object gets an anchor. Inference: each anchor's class from the trunk, and
for object anchors the kept prototype that owns it, voted onto the voxels.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment

from .instance_tokens import InstanceTokens
from .targets import point_targets
from .tube_head import gaussian_term, mlp, sine_encoding
from .two_level_tokens import anchor_counts, anchor_gaussian, masked_bce_dice


def uv_scale(cam, img_w, img_h):
    """[img_w, img_h] as a tensor like cam, to normalise pixel coordinates to [0, 1]."""
    return cam.new_tensor([float(img_w), float(img_h)])


def soft_dice_cost(probs, targets):
    """Dice cost between every predicted ownership [K, N] (probabilities) and every soft target [G, N]."""
    numerator = 2 * probs @ targets.T
    denominator = probs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def soft_dice_loss(probs, targets):
    """Dice loss per mask of probabilities and soft targets [M, N] -> [M]."""
    return 1 - (2 * (probs * targets).sum(-1) + 1) / (probs.sum(-1) + targets.sum(-1) + 1)


@HEADS.register_module()
class AnchorPrototypes(InstanceTokens):
    def __init__(self, gate_init=0.1, similarity_scale=10.0, assign_weight=5.0, pull_weight=1.0,
                 pull_start=0, pull_ramp=0, num_sem_classes=17, point_masks=False, top_anchors=16,
                 point_image=False, image_level=0, image_dims=32, image_in_dims=256, num_views=6, **kwargs):
        super().__init__(num_sem_classes=num_sem_classes, **kwargs)
        # point_masks (23 Oct): every point of an owned anchor also decides whether it belongs to the owner's
        # object (mask embedding . point embedding + the owner's position term), trained on the points of each
        # matched prototype's top anchors (owned first); at inference the rest of an owned anchor gets no ID.
        # Whole-anchor ownership bloats: anchors on an object hold mostly other points (epoch 12: 17.7% of the
        # objects bloated at 0 s, against A5's 10.1%).
        self.point_masks, self.top_anchors = point_masks, top_anchors
        if not point_masks:
            del self.point_embed, self.mask_embed   # a prototype owns whole anchors
        # point_image (24 Oct): the point masks also see the image at each point (the current frame's six cameras,
        # FPN level image_level reduced to image_dims channels), since a point's anchor feature, position and class
        # cannot tell an object's points from its neighbours' in the same anchor (every decoding of proto-warm traded
        # unclaimed objects for bloated ones, never found more)
        self.point_image, self.image_level, self.num_views = point_image, image_level, num_views
        self._appearance = None
        if point_image:
            assert point_masks, 'point_image feeds the point masks'
            C0, pe0 = self.embed_dims, 3 + 6 * self.num_freqs
            self.image_proj = nn.Conv2d(image_in_dims, image_dims, 1)
            self.point_embed = mlp([C0 + pe0 + num_sem_classes + image_dims, C0, C0])
        C, pe_dims = self.embed_dims, 3 + 6 * self.num_freqs
        self.gates.data.fill_(gate_init)        # trained from scratch: the anchors read the prototypes at once
        self.assign_weight, self.pull_weight = assign_weight, pull_weight
        self.pull_start, self.pull_ramp = pull_start, pull_ramp
        # an anchor: its feature, centre, mean class scores and the log spread of its points (m)
        self.anchor_embed = mlp([C + pe_dims + num_sem_classes + 3, C, C])
        self.proto_embed = mlp([C, C, C])
        self.none_logit = mlp([C, C, 1])
        self.log_scale = nn.Parameter(torch.tensor(math.log(similarity_scale)))
        self._match = None
        # trained from scratch: the ramps count from iteration 0, which num_iters keeps across a resume
        # (TubeQueryHead restarts them at a run's first step, for heads fine-tuned from a checkpoint)
        self._ramp_start = 0

    # ------------------------------------------------------------------ the trunk's cycle
    def step(self, i, tokens, query_feat, query_points, cls_score, num_frames):
        """The step after trunk layer i (see InstanceTokens.step). Adds this step's ownership logits
        and makes the next step's attention mask from them."""
        T = num_frames
        feats, pts_n, sem_p, pts_m = self._inputs(
            dict(query_feat=query_feat, all_refine_pts=[query_points], all_cls_scores=[cls_score]), T)
        centres_n = pts_n.mean(3)                                                  # [B, T, A, 3]
        to_frames = lambda x: x.transpose(0, 1).flatten(0, 1)                      # [B, T, ...] -> [T*B, ...]
        mem = to_frames(self.anchor_in(feats))
        mem_pos = to_frames(self.anchor_pos(sine_encoding(centres_n, self.num_freqs)))
        q_pos = self.query_pos.weight[None].expand(tokens.shape[0], -1, -1)
        tokens = self.steps[i](tokens, q_pos, mem, mem_pos, self._attn, T)

        B, K = feats.shape[0], self.num_queries
        qn = self.decoder_norm(tokens).reshape(T, B, K, -1).permute(1, 2, 0, 3)   # [B, K, T, C]
        geo = self.geometry_embed(qn)
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        centre_n = torch.sigmoid(geo[..., :3] + self.ref_logits[None, :, None])
        centre_m = centre_n * (hi - lo) + lo
        scale = self.init_scale * torch.exp(geo[..., 3:].clamp(-3.0, 3.0))
        spread = pts_m.std(3, unbiased=False)                                      # [B, T, A, 3]; 1 point -> 0
        emb = self.anchor_embed(torch.cat([feats, sine_encoding(centres_n, self.num_freqs), sem_p.mean(3),
                                           torch.log(spread + 0.1)], dim=-1))    # [B, T, A, C]
        cos = torch.einsum('bktc,btac->bkta', F.normalize(self.proto_embed(qn).float(), dim=-1),
                           F.normalize(emb.float(), dim=-1))
        sim = self.log_scale.exp() * cos + anchor_gaussian(pts_m.mean(3)[:, None], spread[:, None], centre_m, scale)
        self._preds.append(dict(cls=self.class_embed(qn).mean(2), sim=sim, none=self.none_logit(emb)[..., 0].float(),
                                centre_n=centre_n, centre_m=centre_m, scale=scale))
        if self.point_masks:
            self._preds[-1]['m'] = self.mask_embed(qn)                              # [B, K, T, C]
        with torch.no_grad():  # the next step: each prototype reads only the anchors it wins (k-means attention)
            owner = sim.argmax(1)                                                   # [B, T, A]
            attn = owner[:, None] != torch.arange(K, device=sim.device)[None, :, None, None]
            attn = attn.permute(2, 0, 1, 3).flatten(0, 1)                           # [T*B, K, A], True = blocked
            attn[attn.all(-1)] = False                                              # a prototype without anchors reads all
            self._attn = attn.repeat_interleave(self.num_heads, dim=0)
        update = self.gates[i] * self.feedback[i](query_feat.float(), tokens, tokens, need_weights=False)[0]
        return tokens, update.to(query_feat.dtype)

    def sample_images(self, points, mlvl_feats, occ2img, fut2cur, img_metas):
        """Image features at every point of the last layer, for the point masks: each point moved into the
        current ego frame (fut2cur) and projected into the current frame's cameras (occ2img, the first num_views
        views), sampled from FPN level image_level reduced to image_dims channels, and averaged over the cameras
        that see it (0 where none does), as SparseWorldSampling projects the trunk's own sampling points.
        points [T*B, A, P, 3] normalised (frame-major), mlvl_feats: the neck's levels [B, T_hist*N, C, H, W],
        occ2img [T*B, T_hist*N, 4, 4], fut2cur: T tensors [B, 4, 4]. Stores [T*B, A, P, image_dims]."""
        N = self.num_views
        feat = mlvl_feats[self.image_level][:, :N]                                         # [B, N, C, H, W]
        B, _, _, H, W = feat.shape
        f = self.image_proj(feat.flatten(0, 1).float())                                   # [B*N, D, H, W]
        TB, A, P, _ = points.shape
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        pts = points.detach().float() * (hi - lo) + lo
        pts = torch.cat([pts, torch.ones_like(pts[..., :1])], -1).view(TB, A * P, 4)
        pts = torch.einsum('bij,bnj->bni', torch.cat(fut2cur, 0).float(), pts)             # the current ego frame
        cam = torch.einsum('bvij,bnj->bvni', occ2img[:, :N].float(), pts)                  # [T*B, N, A*P, 4]
        depth = cam[..., 2]
        img_h, img_w = img_metas[0]['img_shape'][0][:2]
        uv = cam[..., :2] / depth.clamp(min=1e-5)[..., None] / uv_scale(cam, img_w, img_h)
        valid = (depth > 1e-5) & (uv > 0).all(-1) & (uv < 1).all(-1)                      # [T*B, N, A*P]
        frames = f.view(B, N, *f.shape[1:])[torch.arange(TB, device=f.device) % B]       # [T*B, N, D, H, W]
        out = F.grid_sample(frames.flatten(0, 1), (uv * 2 - 1).flatten(0, 1)[:, :, None], align_corners=False)
        out = out.view(TB, N, -1, A * P)                                                  # [T*B, N, D, A*P]
        w = valid.float()
        app = (out * w[:, :, None]).sum(1) / w.sum(1).clamp(min=1)[:, None]               # [T*B, D, A*P]
        self._appearance = app.transpose(1, 2).reshape(TB, A, P, -1)

    def _embed_points(self, feats, pts_n, sem_p, app=None):
        """Point embeddings [..., A, P, C] from the anchor features [..., A, C], the points' normalised
        positions [..., A, P, 3], their class scores [..., A, P, S] and (point_image) their image features."""
        parts = [feats[..., None, :].expand(*pts_n.shape[:-1], feats.shape[-1]), sine_encoding(pts_n, self.num_freqs), sem_p]
        if self.point_image:
            parts.append(app)
        return self.point_embed(torch.cat(parts, dim=-1))

    def _frames(self, T):
        """The stored image features as [B, T, A, P, D] (or None)."""
        if self._appearance is None:
            return None
        TB = self._appearance.shape[0]
        return self._appearance.view(T, TB // T, *self._appearance.shape[1:]).transpose(0, 1)

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Losses of every step's ownership, and the instance pull (call after the trunk's forward).
        voxel_semantics / voxel_instances: [T*B, X, Y, Z], frame-major."""
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        B, A, P = feats.shape[0], pts_n.shape[2], pts_n.shape[3]
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        samples = []
        for b in range(B):  # targets from the final points: the share of each anchor's points on each object
            frames, gt_class = [], {}
            for t in range(T):
                ids, valid, id_class, id_centre = point_targets(
                    pts_m[b, t].flatten(0, 1), voxel_semantics[t * B + b], voxel_instances[t * B + b],
                    self.pc_range, self.max_target_dist)
                ids = torch.where(valid, ids, torch.zeros_like(ids))
                gt_class.update({i: id_class[i] for i in ids.unique().tolist() if i > 0})
                frames.append(dict(ids=ids, valid=valid, centres={i: (c - lo) / (hi - lo) for i, c in id_centre.items()}))
            gt_ids = sorted(gt_class)
            g = torch.tensor(gt_ids, dtype=torch.long, device=feats.device)
            counts = torch.stack([anchor_counts(f['ids'], g, A) for f in frames], 1)              # [G, T, A]
            n_valid = torch.stack([f['valid'].view(A, P).sum(1) for f in frames])                 # [T, A]
            extra = {}
            if self.point_masks:  # every final point: its embedding, position, object and validity
                app = self._frames(T)
                emb = self._embed_points(feats[b], pts_n[b], sem_p[b], app[b] if app is not None else None)
                extra = dict(emb=emb.flatten(1, 2), xyz=pts_m[b].flatten(1, 2), counts=counts,
                             ids=torch.stack([f['ids'] for f in frames]),
                             valid=torch.stack([torch.ones_like(f['valid']) if self.far_negatives else f['valid']
                                                for f in frames]).float())
            samples.append(dict(**extra,
                gt_ids=g,
                gt_cls=torch.tensor([gt_class[i] - 1 for i in gt_ids], dtype=torch.long, device=feats.device),
                share=(counts / n_valid.clamp(min=1)[None]).flatten(1).float(),                    # [G, T*A]
                present=torch.tensor([[i in f['centres'] for i in gt_ids] for f in frames], dtype=torch.bool,
                                     device=feats.device).view(T, len(gt_ids)),
                gt_centre=torch.stack([torch.stack([f['centres'].get(i, lo.new_zeros(3)) for i in gt_ids])
                                       if gt_ids else lo.new_zeros(0, 3) for f in frames])))
        num_masks = max(sum(len(s['gt_ids']) for s in samples), 1)

        if self.training:
            if self._ramp_start is None:
                self._ramp_start = int(self.num_iters)
            self.num_iters += 1
        step = int(self.num_iters) - (self._ramp_start or 0)
        ramp = min(1.0, step / self.loss_ramp_iters) if self.loss_ramp_iters > 0 else 1.0
        names = ('cls', 'assign', 'dice', 'centre') + (('pmask', 'pdice') if self.point_masks else ())
        weights = (self.class_weight, self.assign_weight, self.dice_weight, self.centre_weight) \
            + ((self.mask_weight, self.dice_weight) if self.point_masks else ())
        losses = {}
        for stage, pred in enumerate(self._preds):
            prefix = '' if stage == len(self._preds) - 1 else f'd{stage}.'
            for name, weight, value in zip(names, weights, self._stage_loss(pred, samples, num_masks)):
                losses[f'{prefix}loss_inst_{name}'] = ramp * weight * value
        pull = min(1.0, max(0.0, (step - self.pull_start) / self.pull_ramp)) if self.pull_ramp > 0 \
            else float(step >= self.pull_start)
        losses['loss_inst_pull'] = pull * self.pull_weight * self._instance_pull(
            outs['all_refine_pts'][-1], voxel_instances, samples, self._preds[-1], self._match, T)
        return losses

    def _stage_loss(self, pred, samples, num_masks):
        cls, sim, none = pred['cls'], pred['sim'], pred['none']
        K = self.num_queries
        zero = cls.sum() * 0
        l_cls, l_assign, l_dice, l_centre, l_pmask, l_pdice = 0.0, zero, zero, zero, zero, zero
        matches = []
        for b, s in enumerate(samples):
            logp = torch.cat([sim[b], none[b][None]], 0).flatten(1).log_softmax(0)       # [K+1, T*A], per anchor
            target = torch.full((K,), self.num_classes, dtype=torch.long, device=cls.device)
            own = torch.zeros_like(logp)                                                  # soft ownership targets
            q_idx = g_idx = torch.zeros(0, dtype=torch.long, device=cls.device)
            if len(s['gt_ids']):
                Y = s['share']                                                            # [G, T*A]
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
                    dist = torch.cdist(pred['centre_n'][b].transpose(0, 1).float(), s['gt_centre'], p=1) / 3  # [T, K, G]
                    present = s['present'].float()
                    centre_cost = (dist * present[:, None]).sum(0) / present.sum(0).clamp(min=1)
                    cost = (self.class_weight * -cls[b].float().softmax(-1)[:, s['gt_cls']]
                            + self.assign_weight * -(logp[:K] @ Y.T) / Y.sum(1).clamp(min=1e-6)
                            + self.dice_weight * soft_dice_cost(logp[:K].exp(), Y)
                            + self.centre_weight * centre_cost)
                    q, g = linear_sum_assignment(torch.nan_to_num(cost, nan=1e6).cpu().numpy())
                q_idx = torch.as_tensor(q, dtype=torch.long, device=cls.device)
                g_idx = torch.as_tensor(g, dtype=torch.long, device=cls.device)
                target[q_idx] = s['gt_cls'][g_idx]
                own[q_idx] = Y[g_idx]
                l_dice = l_dice + soft_dice_loss(logp[q_idx].exp(), Y[g_idx]).sum() / num_masks
                pres = s['present'][:, g_idx].float()                                       # [T, M]
                err = (pred['centre_n'][b, q_idx].transpose(0, 1) - s['gt_centre'][:, g_idx]).abs().mean(-1)
                l_centre = l_centre + ((err * pres).sum(0) / pres.sum(0).clamp(min=1)).sum() / num_masks
                if self.point_masks:
                    owner = torch.cat([sim[b], none[b][None]], 0).argmax(0).detach()     # [T, A], K = none
                    bce, dice = masked_bce_dice(*self._owned_point_masks(
                        pred['m'][b, q_idx], pred['centre_m'][b, q_idx], pred['scale'][b, q_idx], owner, q_idx, s, g_idx))
                    l_pmask, l_pdice = l_pmask + bce.sum() / num_masks, l_pdice + dice.sum() / num_masks
            own[K] = (1 - own[:K].sum(0)).clamp(min=0)                                      # the rest of each anchor: none
            l_assign = l_assign + -(own * logp).sum(0).mean() / len(samples)
            l_cls = l_cls + F.cross_entropy(cls[b].float(), target, weight=self.empty_weight)
            matches.append((q_idx, g_idx))
        self._match = matches
        if self.point_masks:
            return l_cls / len(samples), l_assign, l_dice, l_centre, l_pmask, l_pdice
        return l_cls / len(samples), l_assign, l_dice, l_centre

    def _owned_point_masks(self, m, centre_m, scale, owner, q_idx, s, g_idx):
        """Point-mask logits, targets and weights [M, T * top * P] of the matched prototypes (m [M, T, C],
        centre_m / scale [M, T, 3]) over their top anchors in each frame: the anchors they own (owner [T, A])
        first, then the anchors holding their object's points, most points first."""
        T, A = owner.shape
        P = s['ids'].shape[1] // A
        counts = s['counts'][g_idx].float()                                                 # [M, T, A]
        owned = (owner[None] == q_idx[:, None, None]).float()                               # [M, T, A]
        key = 4 * owned + 2 * (counts > 0).float() + counts / P
        top = key.topk(min(self.top_anchors, A), dim=-1).indices                            # [M, T, top]
        idx = (top[..., None] * P + torch.arange(P, device=top.device)).flatten(2)          # [M, T, top*P]
        logits, tgt, w = [], [], []
        for t in range(T):
            i_t = idx[:, t]
            logits.append((m[:, t].float() @ s['emb'][t].float().T).gather(1, i_t)
                          + gaussian_term(s['xyz'][t][i_t], centre_m[:, t].float(), scale[:, t].float()))
            tgt.append((s['ids'][t][i_t] == s['gt_ids'][g_idx][:, None]).float())
            w.append(s['valid'][t][i_t])
        return torch.cat(logits, 1), torch.cat(tgt, 1), torch.cat(w, 1)

    def _instance_pull(self, pts, voxel_instances, samples, pred, matches, T):
        """Chamfer distance between the final points of the anchors each matched prototype owns and its
        object's voxels. pts [T*B, A, P, 3] normalised, with the trunk's gradient."""
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        TB, A, P = pts.shape[:3]
        B = TB // T
        pts_m = (pts.float() * (hi - lo) + lo).reshape(T, B, A, P, 3)
        owner = torch.cat([pred['sim'], pred['none'][:, None]], 1).argmax(1).detach()   # [B, T, A], K = none
        terms = []
        for b, (q_idx, g_idx) in enumerate(matches):
            for t in range(T):
                inst = voxel_instances[t * B + b]
                for k, gi in zip(q_idx.tolist(), g_idx.tolist()):
                    vox = (inst == samples[b]['gt_ids'][gi]).nonzero()
                    if len(vox) == 0:
                        continue
                    own = (owner[b, t] == k).nonzero().reshape(-1)
                    if len(own) == 0:                         # every object gets at least its most similar anchor
                        own = pred['sim'][b, k, t].argmax().reshape(1)
                    p = pts_m[t, b, own].reshape(-1, 3)
                    v = (vox.float() + 0.5) * self.voxel_size + lo
                    with torch.no_grad():
                        d = torch.cdist(p.detach(), v)
                    terms.append(F.smooth_l1_loss(p, v[d.argmin(1)], beta=0.2)
                                 + F.smooth_l1_loss(p[d.argmin(0)], v, beta=0.2))
        return torch.stack(terms).mean() if terms else pts.sum() * 0

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, outs, results, steps, ctr_dist_thr=3.0, sem_score_thr=0.5):
        """Add instance IDs to SparseWorldHead.get_occ's results (one dict per frame, B = 1): each object
        anchor's points take the kept prototype that owns the anchor, voted onto the voxels."""
        cfg = self.test_cfg
        T = len(steps)
        feats, pts_n, sem_p, pts_m = self._inputs(outs, T)
        pred = self._preds[-1]
        K, A, P = self.num_queries, pts_n.shape[2], pts_n.shape[3]
        scores, labels = pred['cls'][0].softmax(-1).max(-1)
        kept = ((labels < self.num_classes) & (scores > cfg['score_thr'])).nonzero().squeeze(1)
        prob = torch.cat([pred['sim'][0], pred['none'][0][None]], 0).softmax(0)          # [K+1, T, A]
        owner = prob.argmax(0)                                                            # [T, A]
        index = torch.full((K + 1,), -1, dtype=torch.long, device=prob.device)
        index[kept] = torch.arange(len(kept), device=prob.device)
        query_class = (labels[kept] + 1).tolist()
        # test_cfg gates against bloat (23 Oct): owner_min_prob, an anchor's points get no ID unless its owner's
        # softmax share reaches it; centre_gate k, a point gets no ID beyond k sizes from its owner's centre
        floor, gate = cfg.get('owner_min_prob', 0.0), cfg.get('centre_gate')
        for t in range(T):
            centres = pts_m[0, t].mean(1, keepdim=True)
            score = sem_p[0, t].sum(-1) if cfg.get('occupancy') == 'anchor' else sem_p[0, t].max(-1)[0]
            ok = ((pts_m[0, t] - centres).norm(dim=-1) < ctr_dist_thr) & (score > sem_score_thr)  # the trunk's filter
            anchor_cls = sem_p[0, t].mean(1).argmax(-1)                                    # one class per anchor
            thing = (anchor_cls >= 1) & (anchor_cls <= self.num_classes) & (prob[:, t].max(0)[0] >= floor)
            point_query = torch.where(thing, index[owner[t]], torch.full_like(owner[t], -1)).repeat_interleave(P)
            owned_points = point_query >= 0
            if gate is not None:
                own = owner[t].clamp(max=K - 1)                                             # [A]
                size = pred['scale'][0, own, t][:, None]                                    # [A, 1, 3]
                d = (((pts_m[0, t] - pred['centre_m'][0, own, t][:, None]) / size) ** 2).sum(-1).sqrt()  # [A, P]
                point_query = torch.where(d.flatten() <= gate, point_query, torch.full_like(point_query, -1))
            claimed = owned_points
            if self.point_masks:
                point_query = self._point_gate(pred, t, owner[t], point_query, feats, pts_n, sem_p, pts_m,
                                               cfg.get('point_thr', 0.5))
            # points their owner refused (point gate or centre gate) keep their voxels out of the hole filling,
            # which would otherwise hand them the neighbour's ID again
            veto = claimed & (point_query < 0) if cfg.get('veto_fill', True) else None
            self._vote(results[t], pts_m[0, t].flatten(0, 1), point_query, ok.flatten(), kept, query_class, veto)
        inst_scores = {}
        for j, k in enumerate(kept.tolist()):
            mine = owner == k
            if mine.any():
                inst_scores[k + 1] = float(scores[k]) * float(prob[k][mine].mean())
        for t in range(T):
            results[t]['inst_scores'] = inst_scores
        return results

    def _point_gate(self, pred, t, owner_t, point_query, feats, pts_n, sem_p, pts_m, thr):
        """No ID for the points of an owned anchor that its owner's point mask rejects. owner_t [A] (K = none),
        point_query [A*P] (index into the kept prototypes, -1 = none)."""
        K, (A, P) = self.num_queries, pts_n.shape[2:4]
        own = owner_t.clamp(max=K - 1)
        app = self._frames(pts_n.shape[1])
        emb = self._embed_points(feats[0, t], pts_n[0, t], sem_p[0, t], app[0, t] if app is not None else None)
        logit = (emb * pred['m'][0, own, t][:, None]).sum(-1) \
            + gaussian_term(pts_m[0, t], pred['centre_m'][0, own, t], pred['scale'][0, own, t])     # [A, P]
        return torch.where(logit.flatten().sigmoid() >= thr, point_query, torch.full_like(point_query, -1))
