# WP5 (A7, docs/panoptic_plan.md): SparseWorld-TC's own 600 scene anchors as the panoptic tube
# queries, with the trunk training. The C2 probe (trunk frozen) reached object PQ 3.0 at 0 s on the
# first 300 val samples, above the bar of 2.4 (half of S1's). Recipe from S3 and the WP5b runs: trunk
# rates of R2 (forecaster and neck 2e-6); the branch's gradient reaches the scene points and scores
# of the masks' inputs only through the features; the anchors' own points are detached from the
# centre term. A zero-initialised embedding per anchor index (tube_embed, 1e-4) lets an index carry
# an identity; the trunk starts exactly as released. 25%, 6 epochs: compares with S1 and C2.
_base_ = ['./sw-tc-pano-qprobe.py']

model = dict(
    freeze_trunk=False,
    freeze_backbone=True,
    pts_bbox_head=dict(tube_embed=True),
    instance_head=dict(trunk_grad_inputs=('feat',), detach_anchor_points=True, loss_ramp_iters=2000))
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.02),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.01),
    'tube_embed': dict(lr_mult=1.0)}))
