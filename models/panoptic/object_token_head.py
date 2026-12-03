"""Object tokens that see, move and claim voxels (design 3, SW-PanoObjects; docs/panoptic_plan.md, 31 Oct).

Box tokens detect the objects at 0 s from the cameras and forecast their boxes at the future frames under the ego plan.
Their decoder is SparseBEV's, whose image sampling and adaptive mixing the trunk's layers already are, with weights of
its own (WP5b drifted through the layers it shared with the trunk). Per layer: self-attention among the tokens,
attention to the trunk's anchor features at 0 s (detached), image features sampled at learned points inside each box in
the 8 input frames, each frame's points moved back along the box's velocity, adaptive mixing, and a box update. After
the last layer, MLN on the ego plan gives each token's offset, heading and existence at each future frame.

Why: the class rung is the largest of every model's oracle ladder, mostly objects forecast as stuff, and per-object
image evidence is the usual cure (camera-only, a ResNet-50 at 256 x 704 reaches mAP 0.43 in SparseBEV), while per-voxel
image features did not help the refiner (r3-r6).

Milestone 1 (2 Nov): the detector alone on the frozen trunk (gate: mAP >= 0.30 at 0 s, tools/panoptic/eval_boxes.py).
Targets are tools/panoptic/gen_object_targets.py's boxes, loaded per frame (LoadOccFromFile with_boxes); they share the
labels' IDs, so the future frames need no matching. Boxes are training targets only: they never enter the model.

Milestone 2 (masks=True): the tokens claim the refined voxels. A token's mask logit on a voxel is the agreement of its
per-frame mask embedding with the voxel's (VoxelMaskHead's: the refiner's BEV feature of the column, the position, the
refined class and occupancy probabilities) minus a Gaussian term shaped like its box at that frame, grown by a learned
margin, so a box error shrinks a mask instead of losing the object. Matched tokens learn the masks of their objects'
labelled voxels (the same IDs in every frame), on points drawn from those voxels, from near the box and from anywhere.
At inference each refined occupied voxel, of any class, takes the kept token whose mask is the most confident (score x
probability, at least mask_thr): the token's index is its ID in every frame, and its class replaces the voxel's. The
head's gradient reaches the refiner scaled by refiner_grad (0: the refiner keeps to its own losses, the lesson of d1
and f1) and the trunk's image features only with image_grad.

Shape tokens (design 4, 10 Nov; shape=True): on PanoBench an object's voxels are a prototype mesh placed in its box,
so a token also decodes its object's complete shape in its box frame, a shape term in the mask logit from the token's
embedding and the voxel's position in the box (in box units), and it may take voxels the refiner calls free: the
candidates are the refined occupied voxels and the voxels in the tokens' boxes (training: those of the matched tokens
and every labelled object voxel; inference with test_cfg paint=True: those of the kept tokens). A painted voxel joins
the output with its token's class and ID. A quality head (Sparse4D v3's centerness: exp(-centre error)) scales a
token's score, and only tokens of at least paint_thr quality paint free voxels. Measured on val at 0 s (10 Nov):
painting the true boxes finds 94% of the objects, the detector's boxes as they are 29%, o3's claims 33%, either 40%.

Forecast-following tokens (design 5, 10 Nov; follow_reach=(1.5, 0.75)): the dense forecast places vehicles better
than the tokens do (shifting each detected box onto the forecast's object voxels cut the cars' median centre error from
0.50 to 0.36 m, 10 Nov), and on PanoBench a box's precision is what finds its object. So after the image layers, one
following layer per entry of follow_reach corrects every token's box in every frame from what the refiner forecast
there: it reads the refiner's BEV features and the columns' thing and occupancy probabilities on a follow_grid x
follow_grid lattice over the box grown by that reach (metres per side: the tokens' errors are metres, 0.8 m at 0 s and
2.0 m at 3 s, whatever the box's size; the second layer looks closer), and gives a shift along the box's length, width
and height, a turn, and an update of the token's feature in that frame, which the masks then read. Both start at zero,
so a head loaded without the layers decodes as before. They train on the matched tokens' true boxes in every frame.
The masks, the painting and the saved boxes use the corrected boxes.

Moving tokens (design 7, 12 Nov, the user's motion idea; motion=True): the tokens' boxes move from frame to frame.
Measured on the dev scenes with design 3's tokens (tools/panoptic/analysis/motion_check.py): the forecast head
moves the standing vehicles (78% of them) by 0.07 / 0.16 / 0.25 m at 1 / 2 / 3 s where keeping the box is right; the
moving ones go along their heading (6.35 m per second along it, 0.27 m across); and the head's offset at 1 s is
further from the truth than the token's own velocity (2.47 against 2.17 m). So in place of an offset from 0 s per
frame, the head gives one moving logit per token and one step per frame in the box's own frame: metres along its
length, along its width and up, and a turn. A frame's box is the frame before's moved by its step (move_boxes), the
first step starts from the token's velocity and each later one from the step before (a constant speed and turn
rate), and the head adds a learned change to each. A token whose moving probability is below test_cfg moving_thr
stands: it keeps its 0 s box in every frame, in the masks' training, the claims, the paint rule and design 6's
canvas alike. The steps train on the true boxes of every frame through the frames' centres and headings, as the
offsets did, and now also reach the token's velocity (not its centre, size or heading); the logit trains on whether
the object's true mean speed to its last labelled frame is at least moving_speed.

Tokens beyond the grid (design 8, 14 Nov; det_range, ring_queries): the tokens are detected at 0 s, so an object that
is not in the grid then has no token, and a quarter of the objects at 3 s entered the grid after 0 s (the token
models find 0.8% of them, r1's tube queries 5.0%; tools/panoptic/analysis/moving_breakdown.py). Half of the entering
vehicles were annotated 40 to 56 m away at 0 s (analysis/entering_check.py), and the box targets hold them. So with
det_range the 0 s targets reach det_range metres in x and y instead of the grid's edge, and ring_queries more tokens
start in the ring between the grid and det_range (their own start boxes and features, after the grid's). Their masks
learn nothing on the grid while their objects are outside it and their objects' voxels once inside, with the
labels' IDs, which a scene keeps for an object in every frame. test_cfg ring=False decodes without the ring tokens.
With ring_split (design 8b, 15 Nov) the matching is split: the grid's tokens match only the targets whose 0 s centre
is in the grid's x and y range, the ring's tokens only the others, in two assignments. Design 8 matched every token to
every target and lost VPQ on the grid's vehicles even with the ring tokens left out at test time, so the grid's
tokens then train on design 6's targets.

Tokens in the trunk's loop (design 9t, 18 Nov; anchor_loop, anchor_grad; the supervisor's note to train the add-ons
within SparseWorld-TC's anchor-refinement iterations): the trunk's decoder is a loop of layers that refine its anchors,
and the tokens' layers all read the anchors of its last. With anchor_loop token layer l reads the anchors of the
trunk's layer round((l + 1) * L / T) - 1 (L trunk layers, T token layers: layer l when both have 6), in lockstep with
the loop. anchor_grad scales the gradient of the tokens' losses into those anchor features (0: detached, as before;
the points never get one).

Boxes: [..., 10] = centre (3, metres, the current ego frame), log w, l, h (3), sin and cos of the yaw (2), velocity (2,
m/s). Targets per frame: [n, 12] = centre (3), w, l, h, yaw, velocity (2), Occ3D class, ID, LiDAR + radar points.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import bias_init_with_prob
from mmcv.cnn.bricks.transformer import FFN
from mmcv.runner import BaseModule
from mmdet.models import HEADS
from scipy.optimize import linear_sum_assignment

from ..csrc.wrapper import MSMV_CUDA
from ..sparse_world_sampling import sampling_4d
from ..sparse_world_transformer import AdaptiveMixing
from ..utils import MLN
from .losses import dice_loss, sigmoid_ce_loss
from .tube_head import mlp, sine_encoding


def group_feats(neck_feats, num_frames, num_views, num_groups):
    """The neck's levels [B, T*N, G*C, H, W] in sampling_4d's layout, as SparseWorldTransformerDecoder groups them."""
    out = []
    for feat in neck_feats:
        B, TN, GC, H, W = feat.shape
        feat = feat.reshape(B, num_frames, num_views, num_groups, GC // num_groups, H, W)
        if MSMV_CUDA:  # the CUDA operator takes channels last
            feat = feat.permute(0, 1, 3, 2, 5, 6, 4).reshape(B * num_frames * num_groups, num_views, H, W, -1)
        else:
            feat = feat.permute(0, 1, 3, 4, 2, 5, 6).reshape(B * num_frames * num_groups, -1, num_views, H, W)
        out.append(feat.contiguous())
    return out


def box_targets(rows):
    """Target rows [n, 12] -> boxes [n, 10] in the tokens' parametrisation."""
    yaw = rows[:, 6]
    return torch.cat([rows[:, :3], rows[:, 3:6].clamp(min=1e-3).log(), yaw.sin()[:, None], yaw.cos()[:, None],
                      rows[:, 7:9]], 1)


def refine(box, delta):
    """A layer's boxes from the previous ones [..., 10]: the centre and log size move by delta, heading and velocity
    are predicted afresh."""
    return torch.cat([box[..., :6] + delta[..., :6], delta[..., 6:]], -1)


def box_points(box, offsets):
    """Points [..., P, 3] (metres) at offsets [..., P, 3] in box units (+-0.5 spans the box: along its length, width
    and height) of boxes [..., 10]."""
    lwh = box[..., None, 3:6].exp()[..., [1, 0, 2]]
    local = offsets * lwh
    s, c = box[..., None, 6], box[..., None, 7]
    norm = (s * s + c * c).sqrt().clamp(min=1e-6)
    s, c = s / norm, c / norm
    x = local[..., 0] * c - local[..., 1] * s
    y = local[..., 0] * s + local[..., 1] * c
    return box[..., None, :3] + torch.stack([x, y, local[..., 2]], -1)


def box_frame(box, xyz):
    """Points xyz [..., n, 3] in the frames of boxes [..., 10] (broadcast over n): along the length, along the width,
    up, from the centre; and the boxes' half length, width and height [..., 1, 3]."""
    d = xyz - box[..., None, :3]
    s, c = box[..., None, 6], box[..., None, 7]
    norm = (s * s + c * c).sqrt().clamp(min=1e-6)
    s, c = s / norm, c / norm
    local = torch.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c, d[..., 2]], -1)
    return local, box[..., None, 3:6].exp()[..., [1, 0, 2]] / 2


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    """Sigmoid focal loss, summed."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    pt = p * target + (1 - p) * (1 - target)
    return ((alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce).sum()


class ObjectTokenLayer(BaseModule):
    def __init__(self, embed_dims=256, num_heads=8, num_frames=8, num_views=6, num_groups=4, num_points=8,
                 num_levels=4, num_classes=10, pc_range=(), dropout=0.1, init_cfg=None):
        super().__init__(init_cfg)
        C = embed_dims
        self.num_frames, self.num_views, self.num_groups = num_frames, num_views, num_groups
        self.num_points, self.num_levels = num_points, num_levels
        # persistent: mmcv's checkpoints save every buffer, and infer_sweep.py loads them strictly
        self.register_buffer('lo', torch.tensor(pc_range[:3], dtype=torch.float))
        self.register_buffer('hi', torch.tensor(pc_range[3:], dtype=torch.float))
        self.pos = nn.Sequential(nn.Linear(8, C), nn.LayerNorm(C), nn.ReLU(inplace=True), nn.Linear(C, C))
        self.self_attn = nn.MultiheadAttention(C, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(C, num_heads, dropout=dropout, batch_first=True)
        self.sampling_offset = nn.Linear(C, num_groups * num_points * 3)
        self.scale_weights = nn.Linear(C, num_groups * num_points * num_levels)
        self.mixing = AdaptiveMixing(in_dim=C, in_points=num_points * num_frames, n_groups=num_groups, out_points=32)
        self.ffn = FFN(C, feedforward_channels=512, ffn_drop=dropout)
        self.norms = nn.ModuleList(nn.LayerNorm(C) for _ in range(4))
        self.cls_branch = nn.Sequential(nn.Linear(C, C), nn.LayerNorm(C), nn.ReLU(inplace=True),
                                        nn.Linear(C, num_classes))
        self.reg_branch = nn.Sequential(nn.Linear(C, C), nn.ReLU(inplace=True), nn.Linear(C, 10))

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.sampling_offset.weight)
        nn.init.uniform_(self.sampling_offset.bias, -0.5, 0.5)  # inside the box at the start
        self.mixing.init_weights()
        nn.init.constant_(self.cls_branch[-1].bias, bias_init_with_prob(0.01))
        nn.init.zeros_(self.reg_branch[-1].weight)
        nn.init.zeros_(self.reg_branch[-1].bias)
        self.reg_branch[-1].bias[7] = 1.0  # heading along ego x and no velocity until the layer learns them

    def encode(self, box):
        """The position code's input [..., 8]: normalised centre, log size, heading."""
        return torch.cat([(box[..., :3] - self.lo) / (self.hi - self.lo), box[..., 3:8]], -1)

    def sample(self, feat, box, groups, occ2img, dt, img_hw):
        """Image features [B, Q, G, T*P, C/G] at the boxes' sampling points in the T input frames, each frame's points
        moved back along the box's velocity by that frame's age dt [B, T] (seconds), as SparseBEV."""
        B, Q, _ = feat.shape
        G, P, T, L = self.num_groups, self.num_points, self.num_frames, self.num_levels
        pts = box_points(box, self.sampling_offset(feat).view(B, Q, G * P, 3))              # [B, Q, GP, 3]
        shift = box[:, :, None, None, 8:10] * dt[:, None, :, None, None]                    # [B, Q, T, 1, 2]
        pts = pts[:, :, None] - F.pad(shift, (0, 1))                                         # [B, Q, T, GP, 3]
        w = self.scale_weights(feat).view(B, Q, G, 1, P, L).softmax(-1).expand(B, Q, G, T, P, L)
        eye = torch.eye(4, device=feat.device, dtype=pts.dtype).expand(B, 4, 4)
        return sampling_4d(pts.reshape(B, Q, T, G, P, 3), groups, w, occ2img, [eye], img_hw[0], img_hw[1],
                           self.num_views)

    def forward(self, feat, box, anchors, groups, occ2img, dt, img_hw):
        """feat [B, Q, C], box [B, Q, 10] (the previous layer's, detached), anchors: the trunk's (keys, values)
        [B, A, C] or None. Gives the features, class logits [B, Q, K] and boxes [B, Q, 10]."""
        pos = self.pos(self.encode(box))
        q = feat + pos
        feat = self.norms[0](feat + self.self_attn(q, q, feat, need_weights=False)[0])
        if anchors is not None:
            feat = self.norms[1](feat + self.cross_attn(feat + pos, anchors[0], anchors[1], need_weights=False)[0])
        feat = self.norms[2](self.mixing(self.sample(feat, box, groups, occ2img, dt, img_hw), feat))
        feat = self.norms[3](self.ffn(feat))
        return feat, self.cls_branch(feat), refine(box, self.reg_branch(feat))


class FollowLayer(nn.Module):
    """One following layer (design 5): from a token's feature in a frame and the refiner's maps on its box's lattice
    there, the feature's update and the box's correction, both zero at the start."""

    def __init__(self, embed_dims, map_dims, grid, dims=32):
        super().__init__()
        C = embed_dims
        self.point = mlp([map_dims, 64, dims])
        self.read = nn.Sequential(nn.Linear(grid * grid * dims, C), nn.ReLU(inplace=True), nn.Linear(C, C),
                                  nn.LayerNorm(C))
        self.out = nn.Linear(C, C)
        self.reg = nn.Sequential(nn.Linear(2 * C, C), nn.ReLU(inplace=True), nn.Linear(C, 4))
        for m in (self.out, self.reg[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h, roi):
        """h [..., C], roi [..., G * G, D] -> the update [..., C] and the correction [..., 4]: metres along the box's
        length, along its width and up, and radians of heading."""
        x = self.read(self.point(roi).flatten(-2))
        return self.out(x), self.reg(torch.cat([h, x], -1))


def move_boxes(box, delta):
    """Boxes [..., 10] moved by delta [..., 4]: metres along their length, along their width and up, and a turn
    (radians, counter-clockwise from above)."""
    s, c = box[..., 6], box[..., 7]
    norm = (s * s + c * c).sqrt().clamp(min=1e-6)
    s, c = s / norm, c / norm
    centre = torch.stack([box[..., 0] + delta[..., 0] * c - delta[..., 1] * s,
                          box[..., 1] + delta[..., 0] * s + delta[..., 1] * c, box[..., 2] + delta[..., 2]], -1)
    yaw = torch.atan2(s, c) + delta[..., 3]
    return torch.cat([centre, box[..., 3:6], yaw.sin()[..., None], yaw.cos()[..., None], box[..., 8:10]], -1)


@HEADS.register_module()
class ObjectTokenHead(BaseModule):
    def __init__(self, num_queries=600, embed_dims=256, num_layers=6, num_classes=10, num_frames=8, num_views=6,
                 num_groups=4, num_points=8, num_levels=4, pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4),
                 num_future=3, anchor_attention=True, cls_weight=2.0, box_weight=0.25, future_weight=0.25,
                 exist_weight=0.5, code_weights=(1.0,) * 8 + (0.2, 0.2), min_pts=1, masks=False,
                 grid=(200, 200, 16), bev_dims=128, num_sem_classes=17, num_freqs=10, mask_points=1024,
                 mask_weight=2.0, dice_weight=2.0, mask_margin=0.4, assign_weight=0.0, assign_points=4096,
                 refiner_grad=0.0, image_grad=False, shape=False, shape_dims=32, shape_freqs=6, shape_reach=1.5,
                 paint_points=512, paint_reach=0.4, quality_weight=0.0, follow_reach=(), follow_grid=8,
                 follow_weight=0.5, motion=False, frame_dt=1.0, moving_speed=0.5, moving_weight=0.5,
                 motion_velocity_grad=True, det_range=None, ring_queries=0, ring_split=False, anchor_loop=False,
                 anchor_grad=0.0, test_cfg=None, init_cfg=None):
        super().__init__(init_cfg)
        C = embed_dims
        self.num_queries, self.num_classes, self.num_future = num_queries, num_classes, num_future
        self.num_frames, self.num_views, self.num_groups = num_frames, num_views, num_groups
        self.pc_range = tuple(float(v) for v in pc_range)
        self.weights = dict(cls=cls_weight, box=box_weight, future=future_weight, exist=exist_weight,
                            mask=mask_weight, dice=dice_weight, assign=assign_weight)
        # assign_weight (6 Nov): also train the voxels' assignment, a softmax over every token's mask and no object
        # (_assign_loss), which claim='learned' then applies at test time without thresholds
        self.assign_points = assign_points
        # milestone 2: SparseWorldPanoptic refines first and passes the refiner's outputs (outs['refined'])
        self.masks = self.needs_refined = masks
        self.refiner_grad, self.image_grad = refiner_grad, image_grad
        self.grid, self.num_freqs, self.mask_points = tuple(grid), num_freqs, mask_points
        self.free = num_sem_classes  # the label of a free voxel
        if masks:
            self.voxel_embed = mlp([bev_dims + 3 + 6 * num_freqs + num_sem_classes + 1, C, C])
            self.mask_embed = mlp([C, C, C])
            self.frame_embed = nn.Embedding(num_future + 1, C)
            self.mask_margin = nn.Parameter(torch.tensor(math.log(math.expm1(mask_margin))))  # softplus: metres
            self.mask_sharpness = nn.Parameter(torch.zeros(()))
            if assign_weight > 0:
                self.void_logit = nn.Linear(C, 1)   # a voxel's logit for no object, from its embedding
        # shape (design 4, 10 Nov): the mask logit's shape term, the agreement of a code of the token's embedding with a
        # code of the voxel's position in the token's box (box units, within shape_reach of the centre; 0 beyond).
        # paint_points voxels drawn in each matched token's box grown by paint_reach metres join the training
        # candidates, with every labelled object voxel, so the masks also learn the voxels the refiner calls free
        self.shape = shape and masks
        self.shape_dims, self.shape_freqs, self.shape_reach = shape_dims, shape_freqs, shape_reach
        self.paint_points, self.paint_reach = paint_points, paint_reach
        if self.shape:
            self.shape_tok = nn.Linear(C, shape_dims)
            self.shape_pos = mlp([3 + 6 * shape_freqs, 64, shape_dims])
        # quality_weight (design 4): a token's quality, exp(-its centre error in metres) (Sparse4D v3's centerness),
        # which multiplies its class score at test time
        self.weights['quality'] = quality_weight
        if quality_weight > 0:
            self.quality = nn.Sequential(nn.Linear(C, C), nn.ReLU(inplace=True), nn.Linear(C, 1))
        # follow_reach (design 5): one following layer per entry, which corrects the tokens' boxes in every frame from
        # the refiner's maps on a follow_grid x follow_grid lattice over the box grown by that many metres per side
        self.follow_reach = tuple(float(v) for v in follow_reach) if masks else ()
        self.follow_grid = follow_grid
        self.weights['follow'] = follow_weight
        if self.follow_reach:
            self.follow_layers = nn.ModuleList(FollowLayer(C, bev_dims + num_classes + 1, follow_grid)
                                               for _ in self.follow_reach)
        # motion (design 7): a moving logit per token and a step per future frame in the box's own frame; frame_dt:
        # seconds between the forecast frames; moving_speed (m/s): the true mean speed from which an object moves
        self.motion, self.frame_dt, self.moving_speed = motion, float(frame_dt), float(moving_speed)
        # motion_velocity_grad False (13 Nov): the chain starts from the velocity detached, so the forecast loss trains
        # the motion head alone and leaves the decoder as the controls train it
        self.motion_velocity_grad = motion_velocity_grad
        self.weights['moving'] = moving_weight
        assert not (motion and self.follow_reach), 'moving tokens have no following layers'
        if motion:  # zero at the start, also for a model built without init_weights (smoke_e2e.py's --loose)
            self.motion_head = nn.Sequential(nn.Linear(C, C), nn.ReLU(inplace=True), nn.Linear(C, 1 + num_future * 4))
            nn.init.zeros_(self.motion_head[-1].weight)
            nn.init.zeros_(self.motion_head[-1].bias)
        self.register_buffer('code_weights', torch.tensor(code_weights, dtype=torch.float))
        self.min_pts = min_pts
        self.init_box = nn.Embedding(num_queries, 10)
        self.init_feat = nn.Embedding(num_queries, C)
        # det_range, ring_queries (design 8): the 0 s targets out to det_range metres in x and y; ring_queries tokens
        # that start between the grid and det_range
        self.det_range = None if det_range is None else float(det_range)
        self.ring_queries = ring_queries
        self.ring_split = ring_split   # design 8b: grid tokens to the grid's targets, ring tokens to the others
        self.anchor_loop, self.anchor_grad = anchor_loop, float(anchor_grad)    # design 9t: in lockstep with the loop
        assert not ring_split or ring_queries
        if ring_queries:
            assert self.det_range is not None and self.det_range > max(abs(v) for v in self.pc_range[:2] + self.pc_range[3:5])
            self.ring_box = nn.Embedding(ring_queries, 10)
            self.ring_feat = nn.Embedding(ring_queries, C)
        self.layers = nn.ModuleList(ObjectTokenLayer(C, num_frames=num_frames, num_views=num_views,
                                                     num_groups=num_groups, num_points=num_points,
                                                     num_levels=num_levels, num_classes=num_classes,
                                                     pc_range=self.pc_range) for _ in range(num_layers))
        self.anchor_attention = anchor_attention
        if anchor_attention:
            self.anchor_proj = nn.Sequential(nn.Linear(C, C), nn.LayerNorm(C))
            self.anchor_pos = nn.Sequential(nn.Linear(3, C), nn.ReLU(inplace=True), nn.Linear(C, C))
        self.plan_mln = MLN(16 * (num_future + 1), C)
        self.future = nn.Sequential(nn.Linear(C, C), nn.ReLU(inplace=True), nn.Linear(C, num_future * 6))
        # claim: 'any' lets a token take a refined voxel of any class (as trained); 'thing' only the voxels the refiner
        # labels as a thing class (6 Nov: the stuff around an object became false segments, section 0 of the plan);
        # 'learned' (6 Nov, a head trained with assign_weight) gives each voxel to its most likely owner among every
        # token and no object, without the thresholds and rank; 'learned_sum' (6 Nov) gives a voxel an owner when the
        # tokens together are more likely than no object (the event the cross-entropy calibrates), then the likeliest
        # token, so tokens that share an object's probability no longer leave it to no object. things=True (7 Nov) keeps a
        # learned claim to the voxels the refiner labels as a thing class, as 'thing' does for the hand rules.
        # rank: a voxel goes to the token with the highest score x mask probability ('score', as trained) or mask
        # probability alone ('mask'; 6 Nov: in Boston its masks merge neighbouring cars and barriers)
        # paint (design 4): the voxels in the kept tokens' boxes (grown by paint_reach) join the candidates, free ones
        # too, and a thing claim may take a free voxel; only tokens of at least paint_thr quality take free voxels
        # box_paint (10 Nov, a hand rule; dict(score, complete_below, grow)): after the claims, the boxes of the tokens
        # scoring at least `score` are painted, the surest first: a token without a claimed voxel in the frame, or
        # one whose box is smaller than complete_below m^3, takes every voxel without an ID in its box grown by `grow`
        # metres per side, free ones too (_box_paint). With o3's own boxes at 0.5, 4 m^3 and 0.2 m:
        # VPQ 12.02 / OccSTQ 21.59 on PanoBench's set against the claims' 11.64 / 20.55 (tools/panoptic/baselines.py
        # b3 --paint new --paint-complete 4, chosen on the dev scenes)
        # still_below (12 Nov, a hand rule; m/s): a token slower than that at 0 s stands: it keeps its 0 s box in every
        # future frame (_forecast). On the dev scenes the forecast moves the standing vehicles' centres by 0.07 /
        # 0.16 / 0.25 m at 1 / 2 / 3 s (tools/panoptic/analysis/motion_check.py)
        # moving_thr (design 7, a head with motion): a token whose moving probability is below it stands (None: every
        # token follows its steps). ring (design 8): False decodes without the ring tokens
        self.test_cfg = dict(max_boxes=300, score_thr=0.3, mask_thr=0.5, exist_thr=0.5, claim='any', rank='score',
                             paint=False, paint_thr=0.5, box_paint=None, still_below=None, moving_thr=0.5,
                             ring=True)
        self.test_cfg.update(test_cfg or {})
        # the test_cfg entries that change the tokens' boxes (boxes_key)
        self.box_cfg_keys = ('still_below', 'moving_thr', 'ring')

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        b = self.init_box.weight
        b.zero_()
        for i in range(2):  # centres spread over the grid, 0.5 m above the ego frame's origin
            b[:, i].uniform_(lo[i], hi[i])
        b[:, 2] = 0.5
        b[:, 7] = 1.0
        for layer in self.layers:
            layer.init_weights()
        if self.shape:  # no shape term at the start: a head loaded without one keeps its masks
            nn.init.zeros_(self.shape_tok.weight)
            nn.init.zeros_(self.shape_tok.bias)
        if self.ring_queries:  # the ring tokens' start boxes: uniform between the grid and det_range, as the grid's
            r = self.ring_box.weight
            r.zero_()
            r[:, :2] = self.ring_starts(self.ring_queries)
            r[:, 2] = 0.5
            r[:, 7] = 1.0
        if self.motion:  # at the start every token moves at its own velocity, without a turn
            nn.init.zeros_(self.motion_head[-1].weight)
            nn.init.zeros_(self.motion_head[-1].bias)

    def ring_starts(self, n):
        """n BEV points [n, 2] drawn uniformly in the square of half side det_range outside the grid's rectangle."""
        lo, hi, R = self.pc_range[:2], self.pc_range[3:5], self.det_range
        out = torch.empty(0, 2)
        while len(out) < n:
            xy = (torch.rand(4 * n, 2) * 2 - 1) * R
            outside = (xy[:, 0] < lo[0]) | (xy[:, 0] >= hi[0]) | (xy[:, 1] < lo[1]) | (xy[:, 1] >= hi[1])
            out = torch.cat([out, xy[outside]])
        return out[:n]

    # ------------------------------------------------------------------ the decoder
    def _anchors(self, outs, B):
        """The trunk's anchor features at 0 s as (keys, values) [B, A, C], detached, or None; with anchor_loop a list
        with each token layer's, from its trunk layer (design 9t)."""
        if not self.anchor_attention:
            return None
        if self.anchor_loop:
            L = len(outs['all_query_feats'])
            return [self._anchor_kv(outs['all_query_feats'][t], outs['all_refine_pts'][t], B)
                    for t in self.loop_layers_for(L)]
        return self._anchor_kv(outs['query_feat'], outs['all_refine_pts'][-1], B)

    def loop_layers_for(self, L):
        """The trunk layer each token layer reads with anchor_loop: round((l + 1) * L / T) - 1 for T token layers."""
        T = len(self.layers)
        return [int(round((l + 1) * L / T)) - 1 for l in range(T)]

    def _anchor_kv(self, feat, pts, B):
        """(keys, values) [B, A, C] from one trunk layer's anchor features and points (frame 0); the features carry
        anchor_grad times the tokens' gradient (none at 0), the points none."""
        feat = feat[:B].float()
        feat = feat.detach() if not self.anchor_grad else feat * self.anchor_grad + feat.detach() * (1 - self.anchor_grad)
        centre = pts[:B].detach().float().mean(2)                                              # [B, A, 3], normalised
        v = self.anchor_proj(feat)
        return v + self.anchor_pos(centre), v

    def _decode(self, outs):
        """Per layer: class logits [B, Q, K] and boxes [B, Q, 10]; and the last layer's features [B, Q, C]. If outs
        holds them already (obj_decoded: design 6 decodes once for its canvas and for the losses), those. At test time
        the decoder (_decoder) runs once per sample, head and ring setting (the one test_cfg entry it reads), and its
        output is kept in outs['obj_decoded_test']: the canvas's boxes (token_boxes) and predict read the same
        decoding, as do the decodings infer_sweep.py compares on one forward pass (22 Nov; before, every call ran the
        decoder again). On the GPU the decoder is not bit-reproducible (two runs on the same inputs differ by up to
        7e-4 in a box parameter for o6, 0.02 for o8), and keeping one run changed o6's and o8's outputs about as much
        as running the old code twice did: a voxel's class or ID in at most 4 of 20 samples, 3 voxels in a million
        (tools/panoptic/analysis/decode_once_check.py, 20 dev samples each). In training nothing is kept, and what a
        test kept in outs is dropped."""
        if 'obj_decoded' in outs:
            return outs['obj_decoded']
        if self.training:
            outs.pop('obj_decoded_test', None)
            return self._decoder(outs)
        key = (id(self), bool(self.ring_queries and self.test_cfg.get('ring', True)))
        cache = outs.setdefault('obj_decoded_test', {})
        if key not in cache:
            cache[key] = self._decoder(outs)
        return cache[key]

    def _decoder(self, outs):
        """The token decoder's layers on the trunk's image features (and anchors): what _decode returns."""
        metas = outs['img_metas']
        neck = outs['neck_feats']
        B, dev = neck[0].shape[0], neck[0].device
        lidar2img = torch.as_tensor(np.asarray([m['lidar2img'] for m in metas], np.float32), device=dev)
        ego2lidar = torch.as_tensor(np.asarray([m['ego2lidar'] for m in metas], np.float32), device=dev)
        occ2img = lidar2img @ ego2lidar[:, None]                                              # [B, T*N, 4, 4]
        ts = torch.as_tensor(np.asarray([m['img_timestamp'] for m in metas], np.float64), device=dev)
        ts = ts.view(B, self.num_frames, self.num_views).mean(-1)
        dt = (ts[:, :1] - ts).float()                                                         # [B, T], seconds
        img_hw = metas[0]['img_shape'][0][:2]
        if not self.image_grad:  # the trunk's image features get no gradient from the tokens (WP5b's drift)
            neck = [f.detach() for f in neck]
        groups = group_feats(neck, self.num_frames, self.num_views, self.num_groups)
        anchors = self._anchors(outs, B)
        feat, box = self.init_feat.weight, self.init_box.weight
        if self.ring_queries and (self.training or self.test_cfg.get('ring', True)):   # design 8, after the grid's
            feat, box = torch.cat([feat, self.ring_feat.weight]), torch.cat([box, self.ring_box.weight])
        feat, box = feat[None].expand(B, -1, -1), box[None].expand(B, -1, -1)
        cls_all, box_all = [], []
        for l, layer in enumerate(self.layers):  # the first layer's gradient also moves the learned start boxes
            kv = anchors[l] if isinstance(anchors, list) else anchors                     # design 9t: lockstep
            feat, cls, box = layer(feat, box if l == 0 else box.detach(), kv, groups, occ2img, dt, img_hw)
            cls_all.append(cls)
            box_all.append(box)
        return cls_all, box_all, feat

    def _future(self, feat, outs):
        """Per token and future frame [B, Q, F, 6]: centre offset from 0 s (3, metres, the current ego frame), sin
        and cos of the heading there, existence logit; under the ego plan (MLN)."""
        plan = torch.stack([m.float() for m in outs['fut2cur']], 1).flatten(1)                # [B, 16 (F + 1)]
        f = self.plan_mln(feat, plan[:, None].expand(-1, feat.shape[1], -1))
        return self.future(f).view(*feat.shape[:2], self.num_future, 6)

    def _motion(self, feat, outs, box):
        """Moving tokens (design 7): the forecast in _future's layout [B, Q, F, 6] and the moving logits [B, Q], from
        the last layer's features and boxes [B, Q, 10]. Frame s's box is frame s - 1's moved by step s in its own
        frame (move_boxes: metres along the length, along the width and up, and a turn). Step 1 starts from the
        token's velocity over frame_dt and each later step from the one before; the head adds a change to each. The
        velocity takes the gradient (unless motion_velocity_grad is False); the centre, size and heading the chain
        starts from do not. Existence is _future's."""
        plan = torch.stack([m.float() for m in outs['fut2cur']], 1).flatten(1)
        f = self.plan_mln(feat, plan[:, None].expand(-1, feat.shape[1], -1))
        exist = self.future(f).view(*feat.shape[:2], self.num_future, 6)[..., 5:].float()
        out = self.motion_head(f).float()
        change = out[..., 1:].view(*feat.shape[:2], self.num_future, 4)
        box = box.float()
        start = torch.cat([box[..., :8].detach(), box[..., 8:10]], -1) if self.motion_velocity_grad else box.detach()
        sin, cos = F.normalize(start[..., 6:8], dim=-1).unbind(-1)
        v = start[..., 8:10] * self.frame_dt
        zero = torch.zeros_like(sin)
        step = torch.stack([v[..., 0] * cos + v[..., 1] * sin, v[..., 1] * cos - v[..., 0] * sin, zero, zero], -1)
        cur, rows = start, []
        for k in range(self.num_future):
            step = step + change[:, :, k]
            cur = move_boxes(cur, step)
            rows.append(torch.cat([cur[..., :3] - start[..., :3], cur[..., 6:8], exist[:, :, k]], -1))
        return torch.stack(rows, 2), out[..., 0]

    def _keep_standing(self, fut, box, moving=None):
        """Forecasts [B, Q, F, 6] with the standing tokens' set to their 0 s box in every future frame (no offset, the
        0 s heading; existence kept). Standing: a moving logit [B, Q] (a head with motion) whose probability is below
        test_cfg moving_thr, or a 0 s speed (boxes [B, Q, 10]) below test_cfg still_below."""
        cfg, stand = self.test_cfg, None
        if moving is not None and cfg.get('moving_thr') is not None:
            stand = moving.float().sigmoid() < cfg['moving_thr']
        if cfg.get('still_below') is not None:
            slow = box[..., 8:10].float().norm(dim=-1) < cfg['still_below']
            stand = slow if stand is None else stand | slow
        if stand is None:
            return fut
        heading = F.normalize(box[..., None, 6:8].float(), dim=-1).expand_as(fut[..., 3:5])
        kept = torch.cat([torch.zeros_like(fut[..., :3]), heading, fut[..., 5:]], -1)
        return torch.where(stand[..., None, None], kept, fut)

    def _forecast(self, feat, box, outs, with_moving=False):
        """The forecasts the decoding uses [B, Q, F, 6]: the head's (_motion with motion, else _future), the standing
        tokens keeping their box (_keep_standing). with_moving: also the moving logits [B, Q] (None without motion)."""
        if self.motion:
            fut, moving = self._motion(feat, outs, box)
        else:
            fut, moving = self._future(feat, outs).float(), None
        fut = self._keep_standing(fut, box, moving)
        return (fut, moving) if with_moving else fut

    def _moving_targets(self, gt):
        """From future targets [m, F, 6] (_targets): whether each object moves [m] (its true mean speed from 0 s to
        its last labelled future frame is at least moving_speed) and whether it is labelled in a future frame at all
        [m] (the others give no target)."""
        on = gt[..., 5] > 0
        last = (on * torch.arange(1, on.shape[1] + 1, device=gt.device)).argmax(1)            # [m]
        dist = gt[torch.arange(len(gt), device=gt.device), last, :2].norm(dim=-1)
        return dist / ((last + 1) * self.frame_dt) >= self.moving_speed, on.any(1)

    def boxes_key(self):
        """What of test_cfg the tokens' boxes depend on: a cache of token_boxes is valid for one key."""
        return tuple(repr(self.test_cfg.get(k)) for k in self.box_cfg_keys)

    # ------------------------------------------------------------------ training
    def _targets(self, rows, fut2cur, b, dev):
        """Sample b's targets: 0 s boxes [n, 10], classes [n] (0-based), future boxes [n, F, 6] (centre offset from
        0 s, sin and cos of the heading, in the current ego frame, then existence) and the labels' IDs [n], from its
        per-frame rows [n_t, 12]. The 0 s boxes are those in the grid (with det_range: out to det_range in x and y)
        with at least min_pts LiDAR and radar points."""
        rows = [torch.as_tensor(np.asarray(r), dtype=torch.float, device=dev).view(-1, 12) for r in rows]
        r0 = rows[0]
        lo, hi = r0.new_tensor(self.pc_range[:3]), r0.new_tensor(self.pc_range[3:])
        if self.det_range is not None:  # design 8: the boxes out to det_range in x and y, the grid's heights
            lo[:2], hi[:2] = -self.det_range, self.det_range
        keep = ((r0[:, :3] >= lo) & (r0[:, :3] < hi)).all(1) & (r0[:, 11] >= self.min_pts)
        r0 = r0[keep]
        fut = r0.new_zeros(len(r0), self.num_future, 6)
        for s in range(1, self.num_future + 1):
            r, m = rows[s], fut2cur[s][b].float().to(dev)                                     # frame s -> current
            if not len(r) or not len(r0):
                continue
            same = r0[:, None, 10] == r[None, :, 10]                                          # [n, n_s]
            has, j = same.any(1), same.float().argmax(1)
            c = r[j, :3] @ m[:3, :3].T + m[:3, 3]
            yaw = r[j, 6] + torch.atan2(m[1, 0], m[0, 0])
            fut[:, s - 1] = torch.cat([c - r0[:, :3], yaw.sin()[:, None], yaw.cos()[:, None],
                                       torch.ones_like(yaw)[:, None]], 1) * has[:, None]
        return box_targets(r0), r0[:, 9].long() - 1, fut, r0[:, 10].long()

    def _match(self, cls, box, gt_box, gt_cls, alpha=0.25, gamma=2.0):
        """Hungarian matching of the tokens to the 0 s targets: (token, target) index pairs, by token. With ring_split
        and the ring's tokens present, two assignments: the grid's tokens to the targets whose 0 s centre lies in the
        grid's x and y range (as _targets bounds it: from the lower edge, up to but not at the upper one), the ring's
        tokens to the others; a target beyond the ring tokens' number stays unmatched."""
        if not len(gt_box):
            return cls.new_zeros(0, dtype=torch.long), cls.new_zeros(0, dtype=torch.long)
        with torch.no_grad():
            p = cls.float().sigmoid()[:, gt_cls]                                              # [Q, n]
            cost = (alpha * (1 - p) ** gamma * -(p + 1e-8).log()
                    - (1 - alpha) * p ** gamma * -(1 - p + 1e-8).log()) * self.weights['cls']
            cost = cost + self.weights['box'] * torch.cdist(box.float() * self.code_weights,
                                                            gt_box * self.code_weights, p=1)
            cost = cost.cpu().numpy()
        if self.ring_split and cls.shape[0] > self.num_queries:
            xy = gt_box[:, :2].detach().float().cpu().numpy()
            inside = ((xy >= np.asarray(self.pc_range[:2])) & (xy < np.asarray(self.pc_range[3:5]))).all(1)
            qs, ts = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
            for toks, tgts in ((np.arange(self.num_queries), np.nonzero(inside)[0]),
                               (np.arange(self.num_queries, cls.shape[0]), np.nonzero(~inside)[0])):
                if len(tgts):
                    q, t = linear_sum_assignment(cost[np.ix_(toks, tgts)])
                    qs.append(toks[q])
                    ts.append(tgts[t])
            q, t = np.concatenate(qs), np.concatenate(ts)
            order = np.argsort(q)
            q, t = q[order], t[order]
        else:
            q, t = linear_sum_assignment(cost)
        as_idx = lambda v: torch.as_tensor(v, dtype=torch.long, device=cls.device)
        return as_idx(q), as_idx(t)

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        cls_all, box_all, feat = self._decode(outs)
        B, dev = feat.shape[0], feat.device
        targets = [self._targets(outs['gt_boxes'][b], outs['fut2cur'], b, dev) for b in range(B)]
        n_gt = max(sum(len(t[0]) for t in targets), 1)
        losses = {}
        for l, (cls, box) in enumerate(zip(cls_all, box_all)):
            l_cls, l_box = cls.sum() * 0, box.sum() * 0
            matches = []
            for b, (gt_box, gt_cls, _, _) in enumerate(targets):
                q, t = self._match(cls[b], box[b], gt_box, gt_cls)
                matches.append((q, t))
                onehot = torch.zeros_like(cls[b], dtype=torch.float)
                onehot[q, gt_cls[t]] = 1.0
                l_cls = l_cls + focal_loss(cls[b].float(), onehot)
                l_box = l_box + ((box[b, q].float() - gt_box[t]).abs() * self.code_weights).sum()
            name = '' if l == len(cls_all) - 1 else f'd{l}.'
            losses[f'{name}loss_obj_cls'] = self.weights['cls'] * l_cls / n_gt
            losses[f'{name}loss_obj_box'] = self.weights['box'] * l_box / n_gt
        # the last layer's matches also supervise the future frames: where each matched object is and whether it is
        fut, moving = self._motion(feat, outs, box_all[-1]) if self.motion else (self._future(feat, outs), None)
        l_fut, l_exist, n_fut = fut.sum() * 0, fut.sum() * 0, 0
        for b, (q, t) in enumerate(matches):
            gt, pred = targets[b][2][t], fut[b, q].float()                                    # [m, F, 6]
            l_exist = l_exist + F.binary_cross_entropy_with_logits(pred[..., 5], gt[..., 5], reduction='sum')
            on = gt[..., 5] > 0
            l_fut = l_fut + (pred[..., :5][on] - gt[..., :5][on]).abs().sum()
            n_fut += int(on.sum())
        n_matched = sum(len(q) for q, _ in matches)
        frames = tok = None
        if self.follow_reach:  # the boxes of every frame, corrected from the refiner's forecast there
            raw = self._frame_boxes(box_all[-1].detach().float(), fut.detach().float())
            followed, tok = self._follow(outs, feat.float(), raw)
            losses.update(self._follow_loss(followed, matches, targets))
            frames = followed[-1].detach()
            if n_matched:  # logged, not trained: the matched tokens' centre errors at 0 s (metres), before and after
                for name, f in (('decoder', raw), ('followed', frames)):
                    losses[f'obj_err0_{name}'] = torch.cat([(f[b, q, 0, :3] - targets[b][0][t, :3]).norm(dim=-1)
                                                            for b, (q, t) in enumerate(matches)]).mean()
        if self.weights['quality'] > 0:  # the last layer's matched tokens: how close their centres are
            # with following layers: the token's feature with their updates at 0 s (the frame's embedding left out)
            quality = self.quality(feat if tok is None else tok[:, :, 0] - self.frame_embed.weight[0]).squeeze(-1)
            centres, l_q = box_all[-1][..., :3] if frames is None else frames[:, :, 0, :3], feat.sum() * 0
            for b, (q, t) in enumerate(matches):
                if len(q):
                    err = (centres[b, q].detach().float() - targets[b][0][t, :3]).norm(dim=-1)
                    l_q = l_q + F.binary_cross_entropy_with_logits(quality[b, q].float(), (-err).exp(), reduction='sum')
            losses['loss_obj_quality'] = self.weights['quality'] * l_q / max(n_matched, 1)
        losses['loss_obj_future'] = self.weights['future'] * l_fut / max(n_fut, 1)
        losses['loss_obj_exist'] = self.weights['exist'] * l_exist / max(n_matched * self.num_future, 1)
        if self.motion:  # which matched objects move
            l_mov, n_mov = fut.sum() * 0, 0
            for b, (q, t) in enumerate(matches):
                target, seen = self._moving_targets(targets[b][2][t])
                l_mov = l_mov + F.binary_cross_entropy_with_logits(moving[b, q].float()[seen], target[seen].float(),
                                                                   reduction='sum')
                n_mov += int(seen.sum())
            losses['loss_obj_moving'] = self.weights['moving'] * l_mov / max(n_mov, 1)
            # the masks' boxes are the ones the decoding uses: the tokens the head calls standing keep theirs
            fut = self._keep_standing(fut.detach(), box_all[-1].detach(), moving.detach())
        if self.masks:  # the boxes are the masks' priors: they learn from their own losses
            losses.update(self._mask_losses(outs, feat, box_all[-1].detach(), fut.detach(), matches, targets,
                                            voxel_instances, frames, tok))
        return losses

    # ------------------------------------------------------------------ following the forecast (design 5)
    def _column_maps(self, r, n):
        """What the following layers read of frame-major item n, [bev_dims + K + 1, X, Y]: the refiner's BEV features
        and, per column, the largest probability over the height of each thing class (times the occupancy's) and of
        occupancy."""
        occ = r['occ'][n].float()
        things = r['cls'][n][1:self.num_classes + 1].float() * occ[None]
        return torch.cat([r['bev'][n].float(), things.amax(-1), occ.amax(-1)[None]], 0)

    def _roi(self, maps, box, reach):
        """maps [D, X, Y] read on the lattices of boxes [M, 10] (in the maps' frame): [M, G * G, D], bilinear between
        the columns' centres, zero outside the grid. A lattice has follow_grid x follow_grid points, the centres of
        equal cells that tile the box grown by reach metres per side, along its length first."""
        G = self.follow_grid
        u = (torch.arange(G, device=box.device, dtype=box.dtype) + 0.5) / G - 0.5            # in units of the grown box
        size = box[:, 3:5].exp()[:, [1, 0]] + 2 * reach                                      # [M, 2]: length, width
        along, across = (v.reshape(1, -1) * size[:, k:k + 1] for k, v in enumerate(torch.meshgrid(u, u, indexing='ij')))
        s, c = F.normalize(box[:, 6:8], dim=-1).unsqueeze(-1).unbind(1)                      # [M, 1]
        xy = box[:, None, :2] + torch.stack([along * c - across * s, along * s + across * c], -1)  # [M, GG, 2]
        lo, hi = xy.new_tensor(self.pc_range[:2]), xy.new_tensor(self.pc_range[3:5])
        g = (xy - lo) / (hi - lo) * 2 - 1                                                     # x, y in [-1, 1]
        out = F.grid_sample(maps[None], g[None].flip(-1), align_corners=False)               # rows are x: [1, D, M, GG]
        return out[0].permute(1, 2, 0)

    def _follow(self, outs, feat, frames):
        """The following layers: feat [B, Q, C], frames [B, Q, F + 1, 10] (the tokens' boxes in every frame, in the
        current ego frame). Gives each layer's boxes [B, Q, F + 1, 10], each from the one before, detached, and the
        tokens' per-frame features [B, Q, F + 1, C] (the token's plus the frame's embedding plus the layers'
        updates), which the masks read. A token reads only its own lattice, in the frame's own ego frame."""
        r, B = outs['refined'], feat.shape[0]
        h = feat[:, :, None] + self.frame_embed.weight
        maps = [self._column_maps(r, n) for n in range(B * frames.shape[2])]
        out = []
        for layer, reach in zip(self.follow_layers, self.follow_reach):
            frames = frames.detach()
            roi = torch.stack([torch.stack([
                self._roi(maps[s * B + b], self._to_frame(frames[b, :, s], outs['fut2cur'][s][b]), reach)
                for s in range(frames.shape[2])], 1) for b in range(B)])                      # [B, Q, F + 1, GG, D]
            update, delta = layer(h, roi)
            h = h + update
            frames = move_boxes(frames, delta.float())
            out.append(frames)
        return out, h

    def _follow_loss(self, followed, matches, targets):
        """L1 of each following layer's boxes of the matched tokens against their objects' true boxes, in every frame
        the object is in: the centre (metres) and the heading (sin, cos), in the current ego frame."""
        losses = {}
        for l, frames in enumerate(followed):
            total, n = frames.sum() * 0, 0
            for b, (q, t) in enumerate(matches):
                if not len(q):
                    continue
                gt, fut = targets[b][0][t], targets[b][2][t]                                   # [m, 10], [m, F, 6]
                centre = torch.cat([gt[:, None, :3], gt[:, None, :3] + fut[..., :3]], 1)      # [m, F + 1, 3]
                heading = torch.cat([gt[:, None, 6:8], fut[..., 3:5]], 1)
                on = torch.cat([torch.ones_like(fut[:, :1, 5]), fut[..., 5]], 1) > 0
                pred = frames[b, q].float()
                err = (pred[..., :3] - centre).abs().sum(-1) + (pred[..., 6:8] - heading).abs().sum(-1)
                total, n = total + err[on].sum(), n + int(on.sum())
            name = '' if l == len(followed) - 1 else f'f{l}.'
            losses[f'{name}loss_obj_follow'] = self.weights['follow'] * total / max(n, 1)
        return losses

    # ------------------------------------------------------------------ the masks (milestone 2)
    def _frame_boxes(self, box, fut):
        """Tokens' boxes at every frame [..., F + 1, 10] in the current ego frame from boxes [..., 10] and forecasts
        [..., F, 6]: at 0 s the decoder's, later the forecast centre and heading with the same size and velocity."""
        n = fut.shape[:-1]
        later = torch.cat([box[..., None, :3] + fut[..., :3], box[..., None, 3:6].expand(*n, 3),
                           F.normalize(fut[..., 3:5], dim=-1), box[..., None, 8:10].expand(*n, 2)], -1)
        return torch.cat([box[..., None, :], later], -2)

    @staticmethod
    def _to_frame(box, m):
        """Boxes [..., 10] in the current ego frame moved into the frame whose transform to the current one is m."""
        inv = torch.linalg.inv(m.float())
        c = box[..., :3] @ inv[:3, :3].T + inv[:3, 3]
        yaw = torch.atan2(box[..., 6], box[..., 7]) + torch.atan2(inv[1, 0], inv[0, 0])
        return torch.cat([c, box[..., 3:6], yaw.sin()[..., None], yaw.cos()[..., None], box[..., 8:10]], -1)

    def _centres_of(self, idx):
        """Voxel centres [V, 3] (metres) of grid indices [V, 3]."""
        lo = torch.tensor(self.pc_range[:3], device=idx.device)
        size = (torch.tensor(self.pc_range[3:], device=idx.device) - lo) / torch.tensor(self.grid, device=idx.device)
        return lo + (idx.float() + 0.5) * size

    def _box_voxels(self, box, offsets):
        """Grid indices [M, P, 3] of points at offsets [M, P, 3] in [-1, 1] across boxes [M, 10] grown by paint_reach
        metres per side, and whether each lies in the grid [M, P]."""
        lwh = box[:, None, 3:6].exp()[..., [1, 0, 2]]
        pts = box_points(box, offsets * (0.5 + self.paint_reach / lwh))
        lo = pts.new_tensor(self.pc_range[:3])
        size = (pts.new_tensor(self.pc_range[3:]) - lo) / pts.new_tensor(self.grid)
        idx = ((pts - lo) / size).floor().long()
        return idx, ((idx >= 0) & (idx < idx.new_tensor(self.grid))).all(-1)

    def _pool(self, r, n, visible, labels, boxes):
        """The masks' training candidates of frame-major item n: indices [V, 3] and centres [V, 3] of its camera-visible
        refined occupied voxels and, for shape tokens, also every labelled object voxel (labels [X, Y, Z]: the IDs)
        and paint_points voxels drawn in each of boxes [M, 10] (the matched tokens', in this frame), free ones too."""
        cand = r['occupied'][n].clone()
        if self.shape:
            cand |= labels > 0
            if len(boxes):
                offsets = torch.rand(len(boxes), self.paint_points, 3, device=boxes.device) * 2 - 1
                idx, ok = self._box_voxels(boxes.float(), offsets)
                cand[tuple(idx[ok].T)] = True
        if visible is not None:
            cand &= visible[n].bool()
        idx = cand.nonzero()
        return idx, self._centres_of(idx)

    def _shape(self, emb, local, half):
        """The shape term [M, n] of tokens (embeddings [M, C]) at points whose positions in the tokens' box frames are
        local [M, n, 3] (metres; half [M, 1, 3] the boxes' half sizes): the agreement of the token's shape code with
        the position's, within shape_reach box units of the centre in every axis, and 0 beyond."""
        u = local / half / self.shape_reach
        near = (u.abs() <= 1).all(-1)
        out = local.new_zeros(near.shape)
        if near.any():
            code = self.shape_pos(sine_encoding((u[near] + 1) / 2, self.shape_freqs))
            tok = self.shape_tok(emb)[near.nonzero()[:, 0]]
            out[near] = (tok * code).sum(-1) / math.sqrt(self.shape_dims)
        return out

    def _voxel_embed(self, r, n, idx, xyz):
        """Embeddings [V, C] of voxels, as VoxelMaskHead's: the refiner's BEV feature of the column, the position, the
        refined class and occupancy probabilities."""
        x, y, z = idx.unbind(-1)
        lo, hi = xyz.new_tensor(self.pc_range[:3]), xyz.new_tensor(self.pc_range[3:])
        feats = torch.cat([r['bev'][n][:, x, y].T.float(), sine_encoding((xyz - lo) / (hi - lo), self.num_freqs),
                           r['cls'][n][:, x, y, z].T.float(), r['occ'][n][x, y, z][:, None].float()], -1)
        return self.voxel_embed(feats)

    def _mask_logits(self, emb, box, vox_emb, xyz):
        """Mask logits of tokens (embeddings [M, C], boxes [M, 10] in the voxels' frame) on each token's own voxels
        (vox_emb [M, K, C], xyz [M, K, 3]) or on shared ones ([n, C], [n, 3]): [M, K] or [M, n]."""
        if vox_emb.dim() == 2:
            agree, xyz = emb @ vox_emb.T, xyz[None]
        else:
            agree = (emb[:, None] * vox_emb).sum(-1)
        local, half = box_frame(box, xyz)
        q = (local / (half + F.softplus(self.mask_margin))).pow(2).sum(-1)
        logits = agree / math.sqrt(emb.shape[-1]) - F.softplus(self.mask_sharpness) * q
        return logits + self._shape(emb, local, half) if self.shape else logits

    def _sample_points(self, box, xyz, own, gid, reach=1.5):
        """Per token [M, K] voxel indices, with replacement: a quarter from its object's labelled voxels, half from
        within reach (metres) of its box, a quarter from anywhere. box [M, 10] in the voxels' frame, xyz [V, 3], own [V]
        the voxels' labelled IDs, gid [M] the tokens' objects."""
        local, half = box_frame(box, xyz[None])
        near = (local.abs() <= half + reach).all(-1)                                         # [M, V]
        pos = own[None] == gid[:, None]
        k_pos, k_near = self.mask_points // 4, self.mask_points // 2

        def draw(w, k):  # a token without such voxels draws uniformly
            return torch.multinomial(w.float() + 1e-6, k, replacement=True)
        return torch.cat([draw(pos, k_pos), draw(near, k_near),
                          draw(torch.ones_like(near), self.mask_points - k_pos - k_near)], 1)

    def _mask_losses(self, outs, feat, box, fut, matches, targets, voxel_instances, frames=None, tok=None):
        """BCE and dice of the matched tokens' masks against their objects' labelled voxels, in every frame, on points
        of the camera-visible refined occupied voxels. With assign_weight, also the assignment of those points
        (_assign_loss). frames [B, Q, F + 1, 10] and tok [B, Q, F + 1, C]: the following layers' boxes and per-frame
        features (design 5), in place of the decoder's boxes with the forecast and the token's feature plus the
        frame's embedding."""
        r, B = outs['refined'], feat.shape[0]
        if frames is None:
            frames = self._frame_boxes(box, fut)                                             # [B, Q, F + 1, 10]
        if tok is None:
            tok = feat.float()[:, :, None] + self.frame_embed.weight                         # [B, Q, F + 1, C]
        visible = outs.get('mask_camera')
        assign = self.weights['assign'] > 0
        l_mask, l_dice, l_assign, n, n_assign = feat.sum() * 0, feat.sum() * 0, feat.sum() * 0, 0, 0
        for b, (q, t) in enumerate(matches):
            if not len(q):
                continue
            gid = targets[b][3][t]
            emb = self.mask_embed(tok[b, q].float())                                          # [m, F + 1, C]
            if assign:
                emb_all = self.mask_embed(tok[b].float())                                     # [Q, F + 1, C]
            for s in range(frames.shape[2]):
                item = s * B + b
                fb = self._to_frame(frames[b, q, s], outs['fut2cur'][s][b])
                idx, xyz = self._pool(r, item, visible, voxel_instances[item], fb)
                if not len(idx):
                    continue
                own = voxel_instances[item][tuple(idx.T)].long()
                sel = self._sample_points(fb, xyz, own, gid)                                 # [m, K]
                uniq, inv = sel.unique(return_inverse=True)
                ev_u = self._voxel_embed(r, item, idx[uniq], xyz[uniq])
                logits = self._mask_logits(emb[:, s], fb, ev_u[inv], xyz[sel])              # ev_u[inv]: [m, K, C]
                target = (own[sel] == gid[:, None]).float()
                l_mask = l_mask + sigmoid_ce_loss(logits, target).sum()
                l_dice = l_dice + dice_loss(logits, target).sum()
                n += len(q)
                if assign:
                    fb_all = self._to_frame(frames[b, :, s], outs['fut2cur'][s][b])
                    l_assign = l_assign + self._assign_loss(emb_all[:, s], fb_all, ev_u, xyz[uniq], own[uniq], q, gid)
                    n_assign += 1
        losses = dict(loss_obj_mask=self.weights['mask'] * l_mask / max(n, 1),
                      loss_obj_dice=self.weights['dice'] * l_dice / max(n, 1))
        if assign:
            losses['loss_obj_assign'] = self.weights['assign'] * l_assign / max(n_assign, 1)
        return losses

    @staticmethod
    def _assign_targets(own, q, gid, num_tokens):
        """Each voxel's owner [V] among num_tokens tokens and no object (index num_tokens): the token matched to its
        labelled object, no object where the labels have none (own 0), and -100 (left out) for an object no token is
        matched to (one that appears only later, or fell out of the targets)."""
        same = own[:, None] == gid[None]                                                      # [V, m]
        none = torch.where(own == 0, torch.full_like(own, num_tokens), torch.full_like(own, -100))
        return torch.where(same.any(1), q[same.float().argmax(1)], none)

    def _assign_loss(self, emb, box, vox_emb, xyz, own, q, gid):
        """Cross-entropy of the voxels' assignment (assign_weight, 6 Nov): a voxel's logits are every token's mask
        logit (emb [Q, C] and boxes [Q, 10] in the voxels' frame) and no object's (void_logit of its embedding); its
        target is _assign_targets'. Unlike the masks' BCE, which sees only the matched tokens, it trains the
        competition that claim='learned' decides by at test time: duplicates, neighbours and the stuff around an
        object. Voxels vox_emb [V, C], xyz [V, 3], labelled IDs own [V]: the masks' sampled points, at most
        assign_points of them at random."""
        if len(own) > self.assign_points:
            keep = torch.randperm(len(own), device=own.device)[:self.assign_points]
            vox_emb, xyz, own = vox_emb[keep], xyz[keep], own[keep]
        target = self._assign_targets(own, q, gid, len(emb))
        valid = target >= 0
        if not valid.any():
            return vox_emb.sum() * 0
        logits = torch.cat([self._mask_logits(emb, box, vox_emb, xyz), self.void_logit(vox_emb).T], 0)  # [Q + 1, V]
        return F.cross_entropy(logits.T[valid], target[valid])

    def _paint_candidates(self, res, boxes):
        """For test_cfg paint: one frame's result with the voxels in boxes [k, 10] (this frame's, grown by paint_reach)
        that it does not list yet appended as free, and how many it listed before. A lattice of 40 x 16 x 16 points per
        box finds them: at most 0.3 m apart in a 12 m bus, under a voxel."""
        loc = np.asarray(res['occ_loc']).reshape(-1, 3)
        n = len(loc)
        if not len(boxes):
            return n
        axes = [torch.linspace(-1, 1, k, device=boxes.device) for k in (40, 16, 16)]
        lattice = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).view(1, -1, 3)
        Y, Z = self.grid[1:]
        new = []
        for i in range(0, len(boxes), 32):
            idx, ok = self._box_voxels(boxes[i:i + 32].float(), lattice.expand(len(boxes[i:i + 32]), -1, -1))
            idx = idx[ok]
            new.append(((idx[:, 0] * Y + idx[:, 1]) * Z + idx[:, 2]).unique())
        new = torch.cat(new).unique()
        old = torch.as_tensor(loc.astype(np.int64), device=boxes.device)
        new = new[~torch.isin(new, (old[:, 0] * Y + old[:, 1]) * Z + old[:, 2])].cpu().numpy()
        if not len(new):
            return n
        add = np.stack([new // (Y * Z), new // Z % Y, new % Z], 1)
        res['occ_loc'] = np.concatenate([loc, add.astype(loc.dtype)])
        for key in ('sem_pred', 'sem_pred_trunk'):
            if key in res:
                v = np.asarray(res[key])
                res[key] = np.concatenate([v, np.full(len(new), self.free, v.dtype)])
        return n

    def _inside(self, box, grow):
        """Grid indices [n, 3] of the voxels whose centres lie in box [10] grown by grow metres per side."""
        lo = box.new_tensor(self.pc_range[:3])
        size = (box.new_tensor(self.pc_range[3:]) - lo) / box.new_tensor(self.grid)
        half = box[3:6].exp()[[1, 0, 2]] / 2 + grow                                           # along l, w, h
        r = torch.stack([half[:2].norm(), half[:2].norm(), half[2]])
        a = ((box[:3] - r - lo) / size).floor().long().clamp(min=0).tolist()
        b = torch.minimum(((box[:3] + r - lo) / size).ceil().long(), torch.tensor(self.grid, device=box.device)).tolist()
        if any(hi <= lo_ for lo_, hi in zip(a, b)):
            return torch.zeros(0, 3, dtype=torch.long, device=box.device)
        idx = torch.stack(torch.meshgrid(*[torch.arange(a[k], b[k], device=box.device) for k in range(3)],
                                         indexing='ij'), -1).view(-1, 3)
        local, _ = box_frame(box[None], self._centres_of(idx)[None])
        return idx[(local[0].abs() <= half).all(-1)]

    def _box_paint(self, res, boxes, ids, labels, complete, grow):
        """test_cfg box_paint on one frame's result, after the claims: boxes [k, 10] in this frame, the surest first,
        their IDs [k], Occ3D classes [k] and whether each completes its object [k]. A box whose ID the frame does not
        hold yet, or one that completes, gives its ID and class to every voxel without an ID whose centre lies in the
        box grown by grow metres per side, whatever the voxel was; free ones join the result. A voxel in two boxes
        stays with the first. Returns the IDs that painted. (tools/panoptic/baselines.py's paint_boxes with the
        tokens' IDs, new_only and complete_below, which a test compares it with.)"""
        dev = boxes.device
        loc = torch.as_tensor(np.asarray(res['occ_loc']).reshape(-1, 3).astype(np.int64), device=dev)
        where = tuple(loc.T)
        inst = torch.zeros(self.grid, dtype=torch.long, device=dev)
        sem = torch.full(self.grid, self.free, dtype=torch.long, device=dev)
        listed = torch.zeros(self.grid, dtype=torch.bool, device=dev)
        inst[where] = torch.as_tensor(np.asarray(res['inst_pred']).astype(np.int64), device=dev)
        sem[where] = torch.as_tensor(np.asarray(res['sem_pred']).astype(np.int64), device=dev)
        listed[where] = True
        present, painted = set(inst[where].unique().tolist()), []
        for b, i, c, comp in zip(boxes, ids.tolist(), labels.tolist(), complete.tolist()):
            if i in present and not comp:
                continue
            idx = self._inside(b, grow)
            idx = tuple(idx[inst[tuple(idx.T)] == 0].T)
            if len(idx[0]):
                inst[idx], sem[idx] = i, c
                painted.append(i)
        new = ((inst > 0) & ~listed).nonzero()
        where = tuple(torch.cat([loc, new]).T)
        for key, v in (('sem_pred', sem[where]), ('inst_pred', inst[where])):
            res[key] = v.cpu().numpy().astype(np.asarray(res[key]).dtype)
        res['occ_loc'] = np.concatenate([np.asarray(res['occ_loc']).reshape(-1, 3),
                                         new.cpu().numpy().astype(np.asarray(res['occ_loc']).dtype)])
        if 'sem_pred_trunk' in res:
            v = np.asarray(res['sem_pred_trunk'])
            res['sem_pred_trunk'] = np.concatenate([v, np.full(len(new), self.free, v.dtype)])
        return painted

    def _claim(self, outs, results, feat, box, fut, logits, quality=None, frames=None, tok=None):
        """IDs and classes on the refined voxels (B = 1): each occupied voxel, of any class (claim='any') or of a thing
        class (claim='thing'), takes the kept token whose mask is the most confident (score x probability with
        rank='score', the probability alone with rank='mask'), if that probability is at least mask_thr. The token's
        index + 1 is its ID in every frame, and its class replaces the voxel's. Kept: a score of at least score_thr
        and, in a future frame, an existence probability of at least exist_thr. Its score: the token's times its
        voxels' mean probability. claim='learned' (a head trained with assign_weight): each occupied voxel goes to the
        most probable of every token and no object (the softmax _assign_loss trains), with no thresholds; the
        probability is the softmax's. claim='learned_sum': a voxel has an owner when no object's probability is below
        one half, i.e. below the tokens' together, and the owner is the most probable token. With things=True a learned
        claim takes only the voxels the refiner labels as a thing class. quality [Q] (a head with a quality head):
        each token's quality, which multiplies its score. With test_cfg paint (shape tokens), the voxels in the kept
        tokens' boxes join the frame's candidates as free voxels (_paint_candidates); a token of at least paint_thr
        quality may take a free voxel, which then joins the output with its class and ID, also under a thing claim;
        the candidates no token takes are dropped again. frames [Q, F + 1, 10] and tok [Q, F + 1, C]: the following
        layers' boxes and per-frame features (design 5), as in _mask_losses. With test_cfg box_paint, the surest
        tokens' boxes are then painted beside the claims (_box_paint); a token that only painted scores its own
        score."""
        cfg, r, dev = self.test_cfg, outs['refined'], feat.device
        claims = ('any', 'thing', 'learned', 'learned_sum')
        assert cfg['claim'] in claims and cfg['rank'] in ('score', 'mask'), (cfg['claim'], cfg['rank'])
        learned = cfg['claim'].startswith('learned')
        assert not learned or hasattr(self, 'void_logit'), "claim='learned' needs a head trained with assign_weight"
        score, label = logits.sigmoid().max(-1)                                                # [Q]
        if quality is not None:
            score = score * quality
        paint = cfg.get('paint', False)
        painter = (quality if quality is not None else torch.ones_like(score)) >= cfg.get('paint_thr', 0.5)
        kept = torch.arange(len(score), device=dev) if learned else (score >= cfg['score_thr']).nonzero()[:, 0]
        frames_all = self._frame_boxes(box, fut) if frames is None else frames                 # [Q, F + 1, 10]
        frames = frames_all[kept]                                                              # [k, F + 1, 10]
        exist_all = torch.cat([torch.ones_like(fut[:, :1, 5]), fut[:, :, 5].sigmoid()], 1)     # [Q, F + 1]
        bp, painted = cfg.get('box_paint'), set()
        emb = self.mask_embed(feat[kept][:, None] + self.frame_embed.weight[None] if tok is None else tok[kept])
        exist = torch.cat([torch.ones_like(fut[kept, :1, 5]), fut[kept, :, 5].sigmoid()], 1)   # [k, F + 1]
        mass, count = torch.zeros(len(kept), device=dev), torch.zeros(len(kept), device=dev)
        for t, res in enumerate(results):
            on = torch.arange(len(kept), device=dev) if learned else (exist[:, t] >= cfg['exist_thr']).nonzero()[:, 0]
            fb = self._to_frame(frames[on, t], outs['fut2cur'][t][0]) if len(on) else None
            listed = self._paint_candidates(res, fb[painter[kept[on]]]) if paint and len(on) else None
            sem = torch.as_tensor(np.asarray(res['sem_pred']).astype(np.int64), device=dev)
            inst = torch.zeros_like(sem)
            loc = torch.as_tensor(np.asarray(res['occ_loc']).reshape(-1, 3).astype(np.int64), device=dev)
            if len(on) and len(loc):
                xyz = self._centres_of(loc)
                best_p = torch.zeros(len(loc), device=dev)
                best_k = torch.zeros(len(loc), dtype=torch.long, device=dev)
                taken = torch.zeros(len(loc), dtype=torch.bool, device=dev)
                chunk = 4096 if learned else 16384   # every token's logits: [Q, chunk]
                for i in range(0, len(loc), chunk):
                    sl = slice(i, i + chunk)
                    ve = self._voxel_embed(r, t, loc[sl], xyz[sl])
                    m = self._mask_logits(emb[on, t], fb, ve, xyz[sl])
                    if paint:  # a free voxel only for the tokens sure enough of their boxes
                        m = m.masked_fill(~painter[kept[on]][:, None] & (sem[sl] == self.free)[None], -1e4)
                    if learned:
                        p = torch.cat([m, self.void_logit(ve).T], 0).softmax(0)                  # [k + 1, n]
                        if cfg['claim'] == 'learned_sum':
                            j, taken[sl] = p[:-1].argmax(0), p[-1] < 0.5
                        else:
                            j = p.argmax(0)
                            taken[sl] = j < len(on)
                            j = j.clamp(max=len(on) - 1)
                        best_k[sl], best_p[sl] = on[j], p.gather(0, j[None])[0]
                        continue
                    p = m.sigmoid()
                    j = (p if cfg['rank'] == 'mask' else score[kept[on]][:, None] * p).argmax(0)
                    best_k[sl], best_p[sl] = on[j], p.gather(0, j[None])[0]
                ok = taken if learned else best_p >= cfg['mask_thr']
                if cfg['claim'] == 'thing' or (learned and cfg.get('things', False)):
                    thing = (sem >= 1) & (sem <= self.num_classes)
                    ok &= (thing | (sem == self.free)) if paint else thing
                k = best_k[ok]
                inst[ok], sem[ok] = kept[k] + 1, label[kept[k]] + 1
                mass.index_add_(0, k, best_p[ok])
                count.index_add_(0, k, torch.ones_like(best_p[ok]))
            dtype = np.asarray(res['sem_pred']).dtype
            res['inst_pred'] = inst.cpu().numpy().astype(np.uint16)
            res['sem_pred'] = sem.cpu().numpy().astype(dtype)
            if listed is not None and listed < len(sem):  # the candidates no token took are dropped again
                keep = np.ones(len(sem), bool)
                keep[listed:] = res['inst_pred'][listed:] > 0
                for key in ('occ_loc', 'sem_pred', 'inst_pred', 'sem_pred_trunk'):
                    if key in res:
                        res[key] = np.asarray(res[key])[keep]
            if bp:
                sure = ((score >= bp.get('score', 0.5)) & (exist_all[:, t] >= cfg['exist_thr'])).nonzero()[:, 0]
                sure = sure[score[sure].argsort(descending=True)]
                if len(sure):
                    small = frames_all[sure, t, 3:6].sum(-1).exp() < bp.get('complete_below', 0.0)
                    painted.update(self._box_paint(res, self._to_frame(frames_all[sure, t], outs['fut2cur'][t][0]),
                                                   sure + 1, label[sure] + 1, small, bp.get('grow', 0.2)))
        inst_scores = {i: float(score[i - 1]) for i in painted}
        inst_scores.update({int(kept[k]) + 1: float(score[kept[k]] * mass[k] / count[k])
                            for k in (count > 0).nonzero()[:, 0].tolist()})
        for res in results:
            res['inst_scores'] = inst_scores
        return results

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def token_boxes(self, outs):
        """Per sample, what predict decodes from, for a canvas of the objects (design 6, object_canvas.py): every
        token's box at every frame, each in that frame's own ego frame [Q, F + 1, 10] (with following layers the
        corrected ones); its score [Q] (the class's, times the quality with a quality head) and class [Q] (0-based);
        and its existence probability per frame [Q, F + 1] (1 at 0 s). Also start [Q, F + 1, 10]: its 0 s box seen
        from each frame's ego frame, where the object stood (the canvas's motion channels)."""
        cls_all, box_all, feat = self._decode(outs)
        logits, box = cls_all[-1].float(), box_all[-1].float()
        fut = self._forecast(feat, box, outs)
        frames, tok = self._frame_boxes(box, fut), None                                       # [B, Q, F + 1, 10]
        start = frames[:, :, 0]                                                               # before any correction
        if self.follow_reach:
            followed, tok = self._follow(outs, feat.float(), frames)
            frames = followed[-1]
        score, label = logits.sigmoid().max(-1)
        if self.weights['quality'] > 0:
            quality = self.quality(feat.float() if tok is None else tok[:, :, 0] - self.frame_embed.weight[0])
            score = score * quality.squeeze(-1).sigmoid()
        exist = torch.cat([torch.ones_like(fut[..., :1, 5]), fut[..., 5].sigmoid()], -1)       # [B, Q, F + 1]
        return [dict(boxes=torch.stack([self._to_frame(frames[b, :, t], outs['fut2cur'][t][b])
                                        for t in range(frames.shape[2])], 1),
                     start=torch.stack([self._to_frame(start[b], outs['fut2cur'][t][b])
                                        for t in range(frames.shape[2])], 1),
                     score=score[b], label=label[b], exist=exist[b]) for b in range(len(frames))]

    @torch.no_grad()
    def predict(self, outs, results, steps, **kwargs):
        """The top max_boxes tokens' boxes in results[0]['obj_boxes'] (numpy; centres, wlh, yaw, velocity, Occ3D
        classes, scores, per future frame the centre and heading in the current ego frame and the existence
        probability, and the tokens' indices: a token's ID on the voxels is its index + 1; a head with motion also
        saves the moving probabilities). With following layers
        (design 5) the centres and headings are the corrected ones, and raw_centres, raw_yaw, raw_future_centres and
        raw_future_yaw keep the decoder's. With masks the tokens then claim the refined voxels (_claim); without, the
        voxels keep the trunk's output."""
        cls_all, box_all, feat = self._decode(outs)
        logits, box = cls_all[-1][0].float(), box_all[-1][0].float()
        fut, moving = self._forecast(feat, box_all[-1], outs, with_moving=True)
        fut = fut[0]
        score, label = logits.sigmoid().max(1)
        raw = self._frame_boxes(box, fut)                                                     # [Q, F + 1, 10]
        frames = tok = None
        if self.follow_reach:
            followed, tok = self._follow(outs, feat.float(), raw[None])
            frames, tok = followed[-1][0], tok[0]
        if self.weights['quality'] > 0:
            quality = self.quality(feat[0].float() if tok is None else tok[:, 0] - self.frame_embed.weight[0])
            quality = quality.squeeze(-1).sigmoid()
            score = score * quality
        else:
            quality = None
        top = score.argsort(descending=True)[:self.test_cfg['max_boxes']]
        b, f = box[top], fut[top]

        def boxes(fr, prefix=''):
            return {prefix + 'centres': fr[:, 0, :3], prefix + 'yaw': torch.atan2(fr[:, 0, 6], fr[:, 0, 7]),
                    prefix + 'future_centres': fr[:, 1:, :3],
                    prefix + 'future_yaw': torch.atan2(fr[:, 1:, 6], fr[:, 1:, 7])}
        saved = dict(boxes(raw[top]), wlh=b[:, 3:6].exp(), velocity=b[:, 8:10], classes=label[top] + 1,
                     scores=score[top], future_exist=f[..., 5].sigmoid(), tokens=top)
        if frames is not None:
            saved.update(boxes(raw[top], 'raw_'), **boxes(frames[top]))
        if moving is not None:
            saved['moving'] = moving[0].float().sigmoid()[top]
        results[0]['obj_boxes'] = {k: v.cpu().numpy() for k, v in saved.items()}
        if self.masks:
            return self._claim(outs, results, feat[0].float(), box, fut, logits, quality, frames, tok)
        for r in results:
            r.setdefault('inst_pred', np.zeros(len(np.asarray(r['sem_pred'])), np.uint16))
            r.setdefault('inst_scores', {})
        return results
