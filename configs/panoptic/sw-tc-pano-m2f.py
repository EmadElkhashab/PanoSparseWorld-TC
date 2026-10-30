# Mask2Former inside the trunk (docs/panoptic_plan.md, 19 Oct): 200 instance tokens per frame run in
# SparseWorld-TC's own cycle (models/panoptic/instance_tokens.py). After every decoder layer they take a
# global step over all frames' tokens, masked cross-attention to their frame's anchors, a frame step
# and an FFN, and predict one class per tube and per-frame masks over the trunk's points. The anchors
# read the tokens back through gates that start at zero, so training starts from the released trunk
# exactly. No separate instance head. Trunk at recipe R2's rates (backbone frozen), the tokens at 1e-4;
# the masks read the points and class scores detached (S3's lesson). 25% of the samples, 6 epochs:
# compares with A5 (VPQ 5.6).
_base_ = ['./sw-tc-pano-s1.py']

model = dict(
    freeze_trunk=False,
    freeze_backbone=True,
    instance_head=None,
    pts_bbox_head=dict(instance_tokens=dict(
        type='InstanceTokens',
        num_trunk_layers=6,
        num_queries=200,
        num_classes=10,
        embed_dims=256,
        num_heads=8,
        ffn_dims=2048,
        pc_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4],
        num_points=12544,
        max_target_dist=0.6,
        trunk_grad_inputs=('feat',),
        loss_ramp_iters=2000,
        test_cfg=dict(score_thr=0.5, mask_thr=0.5, overlap_thr=0.5, merge='query'))))
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.02),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.01),
    'instance_tokens': dict(lr_mult=1.0)}))
