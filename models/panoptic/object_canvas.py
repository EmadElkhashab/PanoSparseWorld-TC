"""An object canvas for the dense decoder (design 6's test; docs/panoptic_plan.md, section 0b, 11 Nov).

Designs 3 to 5 let the object tokens label the dense forecast's voxels; the forecast itself never hears of the objects
the tokens found. Here the tokens' boxes are drawn into a BEV canvas per frame (box_canvas), and a second stage of the
voxel refiner reads the refiner's BEV features beside the canvas and corrects the occupancy and class logits
(CanvasStage). The correction starts at zero, so an untrained stage gives the refiner's forecast exactly.

The test asks one question before the full design is built: does the forecast improve when it sees the boxes? The whole
model is frozen (trunk, refiner, tokens) and two copies of the stage train on the same steps: arm 'canvas' reads the
canvas, arm 'ctrl' reads zeros in its place. The arms share the frozen forward pass, the data order and the schedule,
so what 'canvas' gains over 'ctrl' is the canvas's, not a second stage's or six more epochs'.

The full design (11 Nov, after the test held on the dev scenes): the stage trains with the rest of the model
(CanvasStage.joint_refined, called by the detector). The trunk, the refiner and the tokens train as in design 3; the
stage reads the refiner's features and logits (detached) beside a canvas of the tokens' current boxes and trains on
the refiner's losses; and the tokens' masks then train on, and at test time claim, the voxels of the corrected
forecast.

Motion channels (design 7, 12 Nov; CanvasStage motion=True, with a head whose tokens move): the forecast loses moving
objects far faster than standing ones (section 4, RQ3 baseline), and where a moving token goes is uncertain while
where it stood is not. So the canvas also says, on a drawn box, how far its token has come since 0 s, and, on the
cells where a token stood at 0 s, that it has left.
"""
import math

import torch
import torch.nn as nn
from mmcv.runner import BaseModule
from mmdet.models import HEADS

from .object_token_head import box_frame
from .voxel_refiner import ResBlock, conv_gn

EXTRA = 5  # the canvas's channels after the classes: u, v, bottom, top, existence
MOTION = 2  # the motion channels after those: how far the box has moved, a token has left
MOVED_SCALE = 10.0  # metres of displacement at which the moved channel reaches 1


def box_canvas(boxes, score, label, exist, pc_range, grid, num_things=10, score_thr=0.1, exist_thr=0.3, start=None,
               moved_thr=1.0):
    """One frame's canvas [num_things + 5, X, Y] of tokens' boxes [Q, 10] in that frame's ego frame (x, y, z, log w,
    log l, log h, sin, cos, velocity), with scores [Q], classes [Q] (0-based) and existence probabilities [Q].
    A token is drawn if its score is at least score_thr and its existence at least exist_thr, on the BEV cells whose
    centres lie in its footprint; a footprint narrower than a cell's diagonal is widened to it, so every drawn box
    marks at least the cell its centre is in. Channels:
      0 .. num_things - 1   per class, the highest score of that class's boxes on the cell (0: none);
      then, of the highest-scoring box on the cell (0 where there is none): its coordinates of the cell centre along
      its length and width, each from -1 (rear, right) to 1 (front, left); its bottom and top as a share of the
      grid's height; its existence probability.
    With start [Q, 10], the tokens' 0 s boxes seen from this frame's ego frame, two motion channels follow
    ([num_things + 7, X, Y]):
      moved  of the highest-scoring box on the cell, how far its centre is from where it stood at 0 s (BEV metres /
             MOVED_SCALE, at most 1);
      left   on the footprint of a token's 0 s box, the highest score of the tokens (of at least score_thr) that
             stood there and have left: their centre has moved by at least moved_thr metres, or they no longer
             exist (existence below exist_thr)."""
    X, Y = grid[:2]
    canvas = boxes.new_zeros(num_things + EXTRA + (MOTION if start is not None else 0), X * Y)
    keep = ((score >= score_thr) & (exist >= exist_thr)).nonzero()[:, 0]
    lo, hi = boxes.new_tensor(pc_range[:3]).float(), boxes.new_tensor(pc_range[3:]).float()
    cell = (hi[:2] - lo[:2]) / lo.new_tensor([X, Y])
    xs = lo[0] + (torch.arange(X, device=boxes.device) + 0.5) * cell[0]
    ys = lo[1] + (torch.arange(Y, device=boxes.device) + 0.5) * cell[1]
    xy = torch.stack(torch.meshgrid(xs, ys, indexing='ij'), -1).view(-1, 2)                  # [X * Y, 2], x-major
    xyz = torch.cat([xy, xy.new_zeros(len(xy), 1)], -1)[None]
    min_reach = float(cell.max()) * math.sqrt(0.5)                                            # half a cell's diagonal
    if len(keep):
        b, s, c, e = boxes[keep].float(), score[keep].float(), label[keep], exist[keep].float()
        local, half = box_frame(b, xyz)                                                       # [k, X * Y, 3], [k, 1, 3]
        reach = half[..., :2].clamp(min=min_reach)
        inside = (local[..., :2].abs() <= reach).all(-1)                                      # [k, X * Y]
        cover = s[:, None] * inside
        for k in c.unique().tolist():
            canvas[k] = cover[c == k].amax(0)
        top, who = cover.max(0)
        on = (top > 0).float()
        uv = (local[..., :2] / reach).clamp(-1, 1)
        z = ((torch.stack([b[:, 2] - half[:, 0, 2], b[:, 2] + half[:, 0, 2]], 1) - lo[2]) / (hi[2] - lo[2])).clamp(0, 1)
        canvas[num_things] = uv[..., 0].gather(0, who[None])[0] * on
        canvas[num_things + 1] = uv[..., 1].gather(0, who[None])[0] * on
        canvas[num_things + 2] = z[who, 0] * on
        canvas[num_things + 3] = z[who, 1] * on
        canvas[num_things + 4] = e[who] * on
        if start is not None:
            moved = (b[:, :2] - start[keep][:, :2].float()).norm(dim=-1)
            canvas[num_things + EXTRA] = (moved / MOVED_SCALE).clamp(max=1)[who] * on
    if start is not None:
        moved = (boxes[:, :2].float() - start[:, :2].float()).norm(dim=-1)
        gone = ((score >= score_thr) & ((moved >= moved_thr) | (exist < exist_thr))).nonzero()[:, 0]
        if len(gone):
            local, half = box_frame(start[gone].float(), xyz)
            inside = (local[..., :2].abs() <= half[..., :2].clamp(min=min_reach)).all(-1)
            canvas[num_things + EXTRA + 1] = (score[gone].float()[:, None] * inside).amax(0)
    return canvas.view(-1, X, Y)


@HEADS.register_module()
class CanvasStage(BaseModule):
    """A second stage of the voxel refiner per arm: the refiner's BEV features [N, bev_dims, X, Y], the canvas (zeros
    in arm 'ctrl') and the frame's time (0 to 1) go through a 3 x 3 stem and `blocks` residual blocks at full
    resolution, and a 1 x 1 layer that starts at zero gives the change of the occupancy logit and the class logits
    of every height. test_arm: the arm the model decodes with unless the head's test_cfg names one in canvas_arm
    (None: the refiner's own forecast). motion (design 7): the canvas also holds box_canvas's motion channels, from
    the tokens' 0 s boxes (token_boxes' start)."""

    def __init__(self, num_classes=17, num_things=10, bev_dims=128, hidden=128, blocks=3, grid=(200, 200, 16),
                 pc_range=(-40.0, -40.0, -2.0, 40.0, 40.0, 4.4), arms=('canvas', 'ctrl'), score_thr=0.1, exist_thr=0.3,
                 test_arm='canvas', motion=False, moved_thr=1.0, init_cfg=None):
        super().__init__(init_cfg)
        assert set(arms) <= {'canvas', 'ctrl'} and (test_arm is None or test_arm in arms), (arms, test_arm)
        self.num_classes, self.num_things, self.grid = num_classes, num_things, tuple(grid)
        self.pc_range = tuple(float(v) for v in pc_range)
        self.score_thr, self.exist_thr, self.test_arm = score_thr, exist_thr, test_arm
        self.motion, self.moved_thr = motion, moved_thr
        self.canvas_dims = num_things + EXTRA + (MOTION if motion else 0)
        self.nets = nn.ModuleDict({arm: nn.Sequential(
            conv_gn(bev_dims + self.canvas_dims + 1, hidden), *[ResBlock(hidden) for _ in range(blocks)],
            nn.Conv2d(hidden, (1 + num_classes) * self.grid[2], 1)) for arm in arms})
        self._zero_start()

    def _zero_start(self):
        for net in self.nets.values():
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def init_weights(self):
        super().init_weights()
        self._zero_start()

    def canvas(self, tokens, num_frames):
        """The canvases of every frame and sample, frame-major as the refiner's outputs [T * B, K + 5, X, Y] (K + 7
        with motion). tokens: per sample the head's token_boxes (boxes [Q, T, 10] in each frame's ego frame, score,
        label, exist [Q, T]; with motion also start [Q, T, 10], the 0 s boxes seen from each frame)."""
        return torch.stack([box_canvas(s['boxes'][:, t], s['score'], s['label'], s['exist'][:, t], self.pc_range,
                                       self.grid, self.num_things, self.score_thr, self.exist_thr,
                                       start=s['start'][:, t] if self.motion else None, moved_thr=self.moved_thr)
                            for t in range(num_frames) for s in tokens])

    def forward(self, bev, occ_logit, cls_logit, canvas, num_frames, arm):
        """The corrected occupancy logits [N, X, Y, Z] and class logits [N, S, X, Y, Z] of one arm, from the refiner's
        features and logits (features()) and the canvas [N, K + 5, X, Y]; N = num_frames * B, frame-major."""
        N, _, X, Y = bev.shape
        B = N // num_frames
        time = torch.arange(N, device=bev.device).div(B, rounding_mode='floor') / max(num_frames - 1, 1)
        seen = canvas if arm == 'canvas' else torch.zeros_like(canvas)
        x = torch.cat([bev.float(), seen.float(), time.float()[:, None, None, None].expand(N, 1, X, Y)], 1)
        d = self.nets[arm](x).view(N, 1 + self.num_classes, self.grid[2], X, Y).permute(0, 1, 3, 4, 2)
        return occ_logit + d[:, 0], cls_logit + d[:, 1:]

    def loss(self, refiner, feats, tokens, voxel_semantics, mask_camera):
        """Every arm's refiner losses (VoxelRefiner.loss on its corrected logits) as '<arm>.<loss>'. feats: the
        refiner's features() of the frozen model; tokens: the head's token_boxes; labels frame-major [N, X, Y, Z].
        Also, logged and not trained, the refiner's own losses on the same samples as 'base.refine_*': what the arms
        start from, so the training log shows what each arm has gained."""
        bev, occ_logit, cls_logit = (f.detach() for f in feats)
        T = bev.shape[0] // len(tokens)
        canvas = self.canvas(tokens, T)
        with torch.no_grad():
            base = refiner.loss(None, voxel_semantics, mask_camera, logits=(occ_logit, cls_logit))
        losses = {'base.' + k.replace('loss_', ''): v for k, v in base.items()}   # no 'loss' in the name: not summed
        for arm in self.nets:
            logits = self(bev, occ_logit, cls_logit, canvas, T, arm)
            losses.update({f'{arm}.{k}': v for k, v in
                           refiner.loss(None, voxel_semantics, mask_camera, logits=logits).items()})
        return losses

    def joint(self, refiner, feats, tokens, voxel_semantics, mask_camera):
        """The stage trained with the model (design 6): the refiner's losses on the test arm's corrected logits, as
        '<arm>.<loss>', and those logits (occupancy [N, X, Y, Z], classes [N, S, X, Y, Z]). The refiner's features and
        logits are detached, so the stage learns the correction and the refiner trains on its own losses as before."""
        arm = self.test_arm
        bev, occ_logit, cls_logit = (f.detach() for f in feats)
        T = bev.shape[0] // len(tokens)
        logits = self(bev, occ_logit, cls_logit, self.canvas(tokens, T), T, arm)
        losses = {f'{arm}.{k}': v for k, v in refiner.loss(None, voxel_semantics, mask_camera, logits=logits).items()}
        return losses, logits

    def joint_refined(self, refiner, head, outs, feats, voxel_semantics, mask_camera, grad=1.0):
        """One training step of design 6 between the refiner and the head: puts in outs['refined'] what the head's
        masks read (VoxelRefiner.as_refined: the refiner's BEV features, the stage's corrected occupancy and classes,
        the head's gradient into them scaled by grad) and returns the stage's losses. The tokens' decoder runs once:
        its output is kept in outs['obj_decoded'] for the canvas here (the boxes, without a gradient) and for the
        head's losses after. Not for a head with following layers, which would read a forecast before the stage."""
        assert not getattr(head, 'follow_reach', ()), 'the canvas stage trains with a head without following layers'
        outs['obj_decoded'] = head._decode(outs)
        with torch.no_grad():
            tokens = head.token_boxes(outs)
        losses, logits = self.joint(refiner, feats, tokens, voxel_semantics, mask_camera)
        outs['refined'] = refiner.as_refined(feats[0], *logits, grad=grad)
        return losses

    @torch.no_grad()
    def refined(self, refiner, feats, tokens, arm):
        """What a head on the refined voxels reads (VoxelRefiner.as_refined), with one arm's corrected occupancy and
        classes; the BEV features stay the refiner's, which the head's masks trained on."""
        bev, occ_logit, cls_logit = feats
        T = bev.shape[0] // len(tokens)
        return refiner.as_refined(bev, *self(bev, occ_logit, cls_logit, self.canvas(tokens, T), T, arm))
