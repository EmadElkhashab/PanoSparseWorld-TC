# Step 0 of the end-to-end designs (docs/panoptic_plan.md, 31 Oct): r1's recipe (the image-free voxel refiner on the
# frozen S2 + MLN head, 25% of the samples, 6 epochs, from S2 + MLN's weights) with the trunk trained too, at S3's rates
# (configs/panoptic/sw-tc-pano-s3.py: the forecaster and the image neck at 2e-6, the sampling offsets at 1e-6, the
# backbone frozen), keeping its own losses; the refiner's losses reach it only through the anchor features. Against r1
# (full val VPQ 9.5, OccSTQ 19.9): what training the trunk with the dense decoder adds before any new head.
_base_ = ['./r1_voxel_refiner.py']

model = dict(freeze_trunk=False, freeze_backbone=True, voxel_refiner=dict(trunk_grad_inputs=('feat',)))
optimizer = dict(paramwise_cfg=dict(custom_keys={   # r1's lr is 2e-4
    'pts_bbox_head': dict(lr_mult=0.01),
    'img_neck': dict(lr_mult=0.01),
    'sampling_offset': dict(lr_mult=0.005)}))
