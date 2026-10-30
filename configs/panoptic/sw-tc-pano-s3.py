# Stage 3 (docs/panoptic_plan.md, WP4): joint fine-tune. The forecaster and the image neck train
# again at 2e-6 (1% of the forecaster's original 2e-4; sampling offsets 1e-6) with their semantic
# loss; the image backbone stays frozen; the branch keeps 1e-4; the instance loss ramps in over
# about one epoch, and reaches the trunk only through the anchor features (the points and semantic
# scores the branch reads are detached). The first attempt (forecaster 2e-5, neck 1e-4) collapsed the
# forecast within one epoch; the second (these rates) once the instance loss reached full weight.
# Recipe tests R2 and R4 (configs/panoptic/recipe/, 13-14 Oct) picked the rates and the detaching.
# Start from S2 with
#   --override load_from=<S2 work dir>/latest.pth
_base_ = ['./sw-tc-pano-s2.py']

model = dict(freeze_trunk=False, freeze_backbone=True,
             instance_head=dict(loss_ramp_iters=9000, trunk_grad_inputs=('feat',)))
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.02),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.01)}))
total_epochs = 12
