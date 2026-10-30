# The prototype-anchor model warm-started from the released trunk, with point-level ownership and explicit
# occupancy (23 Oct, docs/panoptic_plan.md). From scratch it reached VPQ 2.6 at epoch 12 against A5's 5.6: the
# same segmentation quality but half the recognition, mostly from bloated IDs (whole owned anchors: 17.7% of the
# objects at 0 s against A5's 10.1%) and a weaker forecast.
# - point_masks: each point of an owned anchor also decides whether it belongs to the owner's object; at
#   inference the rest of the anchor gets no ID (object voxels without an ID cost nothing in PQ).
# - anchor_losses: the occupancy is trained as "a correct voxel of its anchor's class", the anchor's class
#   towards its points' class histogram, matching the occupancy decoding.
# - warm start: work_dirs/init/sw-tc-small-anchorclass.pth (tools/panoptic/convert_anchor_class.py): the
#   released checkpoint with each class head turned into one class per anchor (the mean of its per-point class
#   rows) and an occupancy per point starting at 0.8; the prototypes start random. The released trunk trains at a
#   fifth of the rate, its new class heads and the prototypes at the full rate.
# 25% of the data, 6 epochs: compares with A5 (5.6) and the in-trunk Mask2Former (5.3).
_base_ = ['./sw-tc-pano-proto.py']

model = dict(
    pts_bbox_head=dict(
        anchor_losses=dict(occ_weight=1.0, cls_weight=1.0, occ_dist=0.6),
        sem_pull=dict(weight=1.0, start=1000, ramp=3000),
        instance_tokens=dict(point_masks=True, top_anchors=16, loss_ramp_iters=1000, pull_start=2000,
                             pull_ramp=4000)))
data = dict(train=dict(load_interval=4))
optimizer = dict(lr=1e-4, paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.2),
    'cls_branch.6.weight': dict(lr_mult=1.0),
    'cls_branch.6.bias': dict(lr_mult=1.0),
    'instance_tokens': dict(lr_mult=1.0),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.02),
    'img_backbone': dict(lr_mult=0.1)}))
total_epochs = 6
load_from = 'work_dirs/init/sw-tc-small-anchorclass.pth'
