# Step 0 of the end-to-end designs (../panoptic/ablations/e2e0_refiner_joint.py: r1's recipe with the trunk trained too,
# at S3's rates, the refiner's losses reaching it only through the anchor features) on PanoBench (docs/panoptic_plan.md,
# section 0, step 3). The trunk's own loss takes PanoBench's valid masks where Occ3D's camera masks were, as PanoBench's
# training of SparseWorld-TC does.
_base_ = ['./r1_voxel_refiner_pb.py']

model = dict(freeze_trunk=False, freeze_backbone=True, voxel_refiner=dict(trunk_grad_inputs=('feat',)))
optimizer = dict(paramwise_cfg=dict(custom_keys={   # r1's lr is 2e-4
    'pts_bbox_head': dict(lr_mult=0.01),
    'img_neck': dict(lr_mult=0.01),
    'sampling_offset': dict(lr_mult=0.005)}))
