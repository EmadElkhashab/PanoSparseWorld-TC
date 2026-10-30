# Single-class anchors with instance prototypes, trained from scratch (docs/panoptic_plan.md, 20 Oct).
# Each anchor predicts one class and each of its points an occupancy logit (transformer.anchor_class); a
# Chamfer distance within each class gathers an anchor's points on voxels of its class (sem_pull). 200
# prototypes per frame run in the trunk's cycle; every anchor belongs to the prototype (or 'none') that
# dominates its softmax over similarities, which gives the panoptic labels; a matched prototype pulls
# the points of the anchors it owns onto its object (models/panoptic/anchor_prototypes.py).
# From scratch: the image backbone and neck come from the released model (backbone frozen, neck at a
# tenth of the rate); the decoder, anchors, heads and prototypes start from random weights. All the
# training data, 24 epochs (the released model had 70), the original recipe scaled to batch 3.
_base_ = ['./sw-tc-pano-s1.py']

pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
model = dict(
    freeze_trunk=False,
    freeze_backbone=True,
    instance_head=None,
    pts_bbox_head=dict(
        transformer=dict(anchor_class=True),
        sem_pull=dict(weight=1.0, start=2000, ramp=8000),
        instance_tokens=dict(
            type='AnchorPrototypes',
            num_trunk_layers=6,
            num_queries=200,
            num_classes=10,
            embed_dims=256,
            num_heads=8,
            ffn_dims=2048,
            pc_range=pc_range,
            max_target_dist=0.6,
            trunk_grad_inputs=('feat',),
            gate_init=0.1,
            loss_ramp_iters=2000,
            pull_weight=1.0,
            pull_start=5000,
            pull_ramp=10000,
            test_cfg=dict(score_thr=0.5, mask_thr=0.5, overlap_thr=0.5, merge='semantic', fill_holes=True,
                          occupancy='anchor'))),
    # decode a point by its occupancy on its anchor's most likely class (22 Oct; epoch 7: trunk mIoU 15.8 -> 20.1,
    # IoU 32.3 -> 39.1 at 0 s on the 300 samples). Epochs 1-7 of the run were scored without it.
    test_cfg=dict(pts=dict(occupancy='anchor')))
data = dict(train=dict(load_interval=1))
optimizer = dict(lr=1e-4, weight_decay=0.01, paramwise_cfg=dict(custom_keys={
    'img_backbone': dict(lr_mult=0.1),
    'img_neck': dict(lr_mult=0.1),
    'sampling_offset': dict(lr_mult=0.1)}))
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
total_epochs = 24
load_from = 'work_dirs/init/sw-tc-small-encoder.pth'
