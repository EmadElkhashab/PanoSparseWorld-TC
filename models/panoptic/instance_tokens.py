"""Mask2Former queries as tokens inside SparseWorld-TC's decoder (docs/panoptic_plan.md, 19 Oct).

K instance tokens per frame (token k in every frame = one object's tube) run beside the 600 anchors
in the trunk's own cycle. After each trunk layer they take one step of
    global attention over the instance tokens of all frames    (the trunk's temporal step)
    masked cross-attention to their frame's anchors             (Mask2Former: inside the last mask)
    self-attention among their frame's instance tokens          (the trunk's frame step)
    FFN
and predict one class per tube and, per frame, a centre, a size and a mask over the frame's points:
    mask embedding . point embedding - 1/2 ||(x - c) / s||^2,
with the points' positions and class scores read detached (trunk_grad_inputs=('feat',)), so the
instance losses never move the points (S3's collapse). The anchors read their frame's tokens back
through a cross-attention scaled by a gate per layer that starts at zero, so the trunk starts
exactly as released. The tokens start as the anchors do: a learned embedding, the frame's time
embedding and an MLN of the planned ego transform. Matching, losses and inference are
TubeQueryHead's.
"""
import torch
import torch.nn as nn
from mmdet.models import HEADS

from ..utils import MLN
from .tube_head import TubeQueryHead, gaussian_term, sine_encoding


def frames_to_batch(x, num_frames):
    """[T*B, K, C] frame-major -> [B, T*K, C]."""
    TB, K, C = x.shape
    return x.reshape(num_frames, TB // num_frames, K, C).transpose(0, 1).reshape(TB // num_frames, num_frames * K, C)


def batch_to_frames(x, num_frames):
    """[B, T*K, C] -> [T*B, K, C] frame-major."""
    B, TK, C = x.shape
    return x.reshape(B, num_frames, TK // num_frames, C).transpose(0, 1).reshape(num_frames * B, TK // num_frames, C)


class InstanceTokenLayer(nn.Module):
    """One step of the trunk's cycle for the instance tokens."""

    def __init__(self, dims, num_heads, ffn_dims, dropout=0.0):
        super().__init__()
        self.global_attn = nn.MultiheadAttention(dims, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dims, num_heads, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dims, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dims, ffn_dims), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(ffn_dims, dims))
        self.norms = nn.ModuleList([nn.LayerNorm(dims) for _ in range(4)])

    def forward(self, q, q_pos, mem, mem_pos, attn_mask, num_frames):
        """q, q_pos [T*B, K, C] frame-major; mem, mem_pos [T*B, A, C]; attn_mask [T*B*heads, K, A]."""
        g, gp = frames_to_batch(q, num_frames), frames_to_batch(q_pos, num_frames)
        g = self.norms[0](g + self.global_attn(g + gp, g + gp, g, need_weights=False)[0])
        q = batch_to_frames(g, num_frames)
        q = self.norms[1](q + self.cross_attn(q + q_pos, mem + mem_pos, mem, attn_mask=attn_mask,
                                              need_weights=False)[0])
        q = self.norms[2](q + self.self_attn(q + q_pos, q + q_pos, q, need_weights=False)[0])
        return self.norms[3](q + self.ffn(q))


@HEADS.register_module()
class InstanceTokens(TubeQueryHead):
    def __init__(self, num_trunk_layers=6, ffn_dims=2048, dropout=0.0, **kwargs):
        kwargs['num_layers'] = 0  # the steps below run inside the trunk's layers instead
        super().__init__(ffn_dims=ffn_dims, dropout=dropout, **kwargs)
        del self.time_proj        # the tokens take the trunk's own time embedding
        C, H = self.embed_dims, self.num_heads
        self.traj = MLN(16, C)    # the planned ego transform, as the trunk's pe_mln gives it to the anchors
        self.steps = nn.ModuleList([InstanceTokenLayer(C, H, ffn_dims, dropout) for _ in range(num_trunk_layers)])
        self.feedback = nn.ModuleList([nn.MultiheadAttention(C, H, batch_first=True) for _ in range(num_trunk_layers)])
        self.gates = nn.Parameter(torch.zeros(num_trunk_layers))  # the anchors read the tokens once these grow
        self._preds, self._attn = [], None

    def init_tokens(self, time_embed, traj):
        """Every frame's tokens: the learned embedding plus the frame's time embedding, then the MLN
        of the planned ego transform. time_embed [T*B, 1, C], traj [T*B, 1, 16]."""
        q = self.query_feat.weight[None].expand(time_embed.shape[0], -1, -1) + time_embed.float()
        self._preds, self._attn = [], None
        return self.traj(q, traj.float().expand(-1, self.num_queries, -1))

    def step(self, i, tokens, query_feat, query_points, cls_score, num_frames):
        """The step after trunk layer i. query_feat [T*B, A, C], query_points [T*B, A, P, 3]
        (normalised), cls_score [T*B, A, P, S] (logits), all frame-major. Returns the new tokens and
        the anchors' update, which is zero while gate i is zero."""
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
        m = self.mask_embed(qn)
        geo = self.geometry_embed(qn)
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        centre_n = torch.sigmoid(geo[..., :3] + self.ref_logits[None, :, None])
        centre_m = centre_n * (hi - lo) + lo
        scale = self.init_scale * torch.exp(geo[..., 3:].clamp(-3.0, 3.0))
        self._preds.append(dict(cls=self.class_embed(qn).mean(2), m=m, centre_n=centre_n, centre_m=centre_m,
                                scale=scale))
        with torch.no_grad():  # the next step attends only to anchors inside each token's mask
            anchor_emb = self.point_embed(torch.cat(
                [feats, sine_encoding(centres_n, self.num_freqs), sem_p.mean(3)], dim=-1))  # [B, T, A, C]
            logits = (torch.einsum('bktc,btac->bkta', m, anchor_emb)
                      + gaussian_term(pts_m.mean(3)[:, None], centre_m, scale))           # [B, K, T, A]
            attn = (logits.sigmoid() < 0.5).permute(2, 0, 1, 3).flatten(0, 1)             # [T*B, K, A]
            attn[attn.all(-1)] = False                                                    # empty-mask guard
            self._attn = attn.repeat_interleave(self.num_heads, dim=0)
        update = self.gates[i] * self.feedback[i](query_feat.float(), tokens, tokens, need_weights=False)[0]
        return tokens, update.to(query_feat.dtype)

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """Losses of every step's predictions, as TubeQueryHead's (call after the trunk's forward)."""
        return super().loss(outs, voxel_semantics, voxel_instances, steps)

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        return self._preds
