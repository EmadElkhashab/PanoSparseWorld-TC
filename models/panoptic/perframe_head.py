"""Per-frame queries with MinVIS association (A1 / B4, integration plan option D, RQ2).

The tube head's decoder, run on each forecast frame separately: the queries read only that
frame's anchors, are matched to that frame's instances and predict a class per frame, so a query
has no identity over time. At inference frame t's queries take the IDs of frame t-1's queries they
match best (Hungarian on the cosine similarity of their decoder embeddings, as in MinVIS), and
the IDs can switch between frames, which tube queries rule out by construction.
"""
import numpy as np
import torch
import torch.nn.functional as F
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment

from .tube_head import TubeQueryHead


def frame_outputs(outs, t, num_frames):
    """The trunk outputs the branch reads ([T*B, ...] frame-major), cut to frame t."""
    def cut(x):
        b = x.shape[0] // num_frames
        return x[t * b:(t + 1) * b]
    out = dict(query_feat=cut(outs['query_feat']), all_refine_pts=[cut(outs['all_refine_pts'][-1])],
               all_cls_scores=[cut(outs['all_cls_scores'][-1])])
    if 'fut2cur' in outs:
        out['fut2cur'] = [outs['fut2cur'][t]]
    return out


@HEADS.register_module()
class PerFrameQueryHead(TubeQueryHead):
    _last_q = None

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        """The tube head's losses on each frame alone, averaged over the frames."""
        T = len(steps)
        B = voxel_semantics.shape[0] // T
        start = self.num_iters.clone()
        losses = {}
        for t in range(T):
            self.num_iters.copy_(start)  # one ramp step per training step, not per frame
            frame = super().loss(frame_outputs(outs, t, T), voxel_semantics[t * B:(t + 1) * B],
                                 voxel_instances[t * B:(t + 1) * B], [steps[t]])
            for k, v in frame.items():
                losses[k] = losses.get(k, 0) + v / T
        return losses

    def predict(self, outs, results, steps, **kwargs):
        """Each frame through the tube head's inference, then IDs linked frame to frame."""
        T = len(steps)
        prev_q, prev_ids, scores = None, None, {}
        for t in range(T):
            super().predict(frame_outputs(outs, t, T), results[t:t + 1], [steps[t]], **kwargs)
            q = F.normalize(self._last_q[0], dim=-1)                                # [K, C]
            if prev_q is None:
                ids = torch.arange(1, len(q) + 1)
            else:
                rows, cols = linear_sum_assignment(-(prev_q @ q.T).cpu().numpy())
                ids = torch.zeros(len(q), dtype=torch.long)
                ids[torch.as_tensor(cols)] = prev_ids[torch.as_tensor(rows)]
            relabel = torch.cat([torch.zeros(1, dtype=torch.long), ids]).numpy()       # query ID j + 1 -> linked ID
            results[t]['inst_pred'] = relabel[results[t]['inst_pred']].astype(np.uint16)
            for i, s in results[t]['inst_scores'].items():
                scores.setdefault(int(relabel[i]), []).append(s)
            prev_q, prev_ids = q, ids
        merged = {i: sum(s) / len(s) for i, s in scores.items()}  # one confidence per ID over the sequence
        for r in results:
            r['inst_scores'] = merged
        return results

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        preds = super()._decode(feats, pts_n, sem_p, pts_m, steps)
        self._last_q = self.decoder_norm(preds[-1]['q']).detach()
        return preds

    def _predict(self, q, te, anchor_emb, anchor_xyz, ref, traj=None):
        pred, attn = super()._predict(q, te, anchor_emb, anchor_xyz, ref, traj)
        pred['q'] = q  # the query embeddings, for the association at inference
        return pred, attn
