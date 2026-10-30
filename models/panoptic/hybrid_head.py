"""Hybrid (WP5c): the trunk's object anchors initialise a small tube decoder.

The trunk carries K object anchors beside its scene anchors (SparseWorldHead(num_obj_queries=K), as
in WP5b). After every trunk layer they predict tubes as in ObjectAnchorHead. The last layer's
anchors then become the queries of a TubeQueryHead decoder (two layers by default), which refines
the tubes by masked cross-attention over the scene anchors of all frames:
    query           = projection of the anchor's features, averaged over the frames
    query position  = anchor_pos(sine encoding of the anchor's mean point centroid)
    reference       = the anchor's point centroid per frame (in place of the learned ref_logits)
Every stage is supervised: the trunk layers' (as WP5b) and the decoder's (as the tube head).
"""
import torch
import torch.nn as nn
from mmdet.models import HEADS

from .object_anchor_head import anchor_preds, split_anchors
from .tube_head import TubeQueryHead, sine_encoding


@HEADS.register_module()
class HybridAnchorTubeHead(TubeQueryHead):
    def __init__(self, num_layers=2, **kwargs):
        super().__init__(num_layers=num_layers, **kwargs)
        for name in ('query_feat', 'query_pos', 'ref_logits'):  # the queries come from the trunk
            delattr(self, name)
        self.query_in = nn.Sequential(nn.Linear(self.embed_dims, self.embed_dims), nn.LayerNorm(self.embed_dims))
        self._outs = None

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        self._outs = outs
        return super().loss(outs, voxel_semantics, voxel_instances, steps)

    def predict(self, outs, results, steps, **kwargs):
        self._outs = outs
        return super().predict(outs, results, steps, **kwargs)

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        """The trunk layers' predictions of the object anchors, then the decoder's, started from
        the last trunk layer's anchors."""
        T = len(steps)
        obj_feats, obj_pts = self._outs['obj_query_feats'], self._outs['obj_refine_pts']
        preds = [anchor_preds(self, f, p, T) for f, p in zip(obj_feats, obj_pts)]
        f = split_anchors(obj_feats[-1], T, self.trunk_grad_scale)                          # [B, K, T, C]
        c = split_anchors(obj_pts[-1], T, self.trunk_grad_scale).mean(3).clamp(1e-4, 1 - 1e-4)  # [B, K, T, 3]
        q = self.query_in(f.mean(2))
        q_pos = self.anchor_pos(sine_encoding(c.mean(2), self.num_freqs))
        return preds + self._run_decoder(q, q_pos, torch.logit(c),
                                         self._memory(feats, pts_n, sem_p, pts_m, steps))
