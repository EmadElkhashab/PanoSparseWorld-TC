# WP5b (docs/panoptic_plan.md, ablation A7b): 200 object anchors inside the trunk, beside the 600
# scene anchors. They run through the trunk's layers (image sampling at their own points,
# temporal and self-attention); the scene anchors never attend to them. Each object anchor is
# one object's tube: one class, and per frame a mask over the scene points centred on its own
# points. The trunk trains at S3's rates (backbone frozen; forecaster and image neck at 2e-6,
# sampling offsets 1e-6); the object-anchor embeddings and the new branches train at 1e-4; the
# instance loss ramps in over 2,000 steps. 25% subset, 6 epochs, from the released
# SparseWorld-TC-Small weights, so it compares with S1.
_base_ = ['./sw-tc-pano-s1.py']

model = dict(
    freeze_trunk=False,
    freeze_backbone=True,
    pts_bbox_head=dict(num_obj_queries=200),
    instance_head=dict(type='ObjectAnchorHead', loss_ramp_iters=2000))
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.02),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.01),
    'obj_init_points': dict(lr_mult=1.0),
    'obj_query_feat': dict(lr_mult=1.0)}))
total_epochs = 6
