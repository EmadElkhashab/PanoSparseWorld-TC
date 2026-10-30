"""Object anchors (WP5b): instance predictions from extra anchors that run through the trunk.

SparseWorldHead(num_obj_queries=K) appends K object anchors to its 600 scene anchors. They go
through the same decoder layers (image sampling at their own points, temporal attention over
all frames, self-attention), while the scene anchors never attend to them, so the scene outputs
stay those of the trunk. After every layer each object anchor predicts one class for its tube
and, per frame, a mask over the scene anchors' points centred on its own points:
    m_kt · E(x) - 1/2 ||(x - c_kt) / s_kt||^2,   c_kt = centroid of the anchor's points + offset
Matching, losses and inference are TubeQueryHead's; only the queries differ.

source='scene' reads the 600 scene anchors instead (WP5 and its probe C2; set num_queries=600).
detach_anchor_points=True keeps the instance loss from moving the anchors' points through the centre
term (WP5, whose anchors are the forecast's own: that path collapsed S3).
"""
import torch
from mmdet.models import HEADS

from .tube_head import TubeQueryHead, grad_scale

SOURCES = dict(object=('obj_query_feats', 'obj_refine_pts'), scene=('all_query_feats', 'all_refine_pts'))


def split_anchors(x, num_frames, scale):
    """[T*B, K, ...] frame-major -> [B, K, T, ...], with the gradient into the trunk scaled."""
    x = x.reshape(num_frames, x.shape[0] // num_frames, *x.shape[1:]).float()
    return grad_scale(x.permute(1, 2, 0, *range(3, x.dim())), scale)


def anchor_preds(head, feats, pts, num_frames):
    """Tube predictions of the anchors of one trunk layer (features [T*B, K, C], normalised points
    [T*B, K, P, 3]) with head's prediction modules: one class per tube; per frame a mask embedding,
    a centre (the anchor's point centroid + an offset) and a size."""
    lo, hi = head.pc_range[:3], head.pc_range[3:]
    qn = head.decoder_norm(split_anchors(feats, num_frames, head.trunk_grad_scale))        # [B, K, T, C]
    if getattr(head, 'detach_anchor_points', False):
        pts = pts.detach()
    centroid = split_anchors(pts, num_frames, head.trunk_grad_scale).mean(3) * (hi - lo) + lo  # metres
    geo = head.geometry_embed(qn)
    centre_m = centroid + geo[..., :3]
    scale = head.init_scale * torch.exp(geo[..., 3:].clamp(-3.0, 3.0))
    return dict(cls=head.class_embed(qn).mean(2), m=head.mask_embed(qn),
                centre_n=(centre_m - lo) / (hi - lo), centre_m=centre_m, scale=scale)


@HEADS.register_module()
class ObjectAnchorHead(TubeQueryHead):
    def __init__(self, source='object', detach_anchor_points=False, **kwargs):
        kwargs['num_layers'] = 0  # no decoder of its own: the queries come from the trunk
        super().__init__(**kwargs)
        for name in ('query_feat', 'query_pos', 'ref_logits', 'anchor_in', 'anchor_pos', 'time_proj', 'layers'):
            delattr(self, name)
        self.source = source
        self.detach_anchor_points = detach_anchor_points
        self._outs = None

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        self._outs = outs
        return super().loss(outs, voxel_semantics, voxel_instances, steps)

    def predict(self, outs, results, steps, **kwargs):
        self._outs = outs
        return super().predict(outs, results, steps, **kwargs)

    def _decode(self, feats, pts_n, sem_p, pts_m, steps):
        """Predictions after every trunk layer, from the anchors' features and points."""
        feat_key, pts_key = SOURCES[self.source]
        return [anchor_preds(self, f, p, len(steps)) for f, p in zip(self._outs[feat_key], self._outs[pts_key])]
