# Design 1, SW-PanoDense (docs/panoptic_plan.md, 31 Oct): step 0's end-to-end model (trunk at S3's rates, the refiner)
# with tube queries that read the refiner's BEV tokens (stride 4: 2,500 per frame) and whose masks cover the refined
# voxels (models/panoptic/dense_tube_head.py), in place of the frozen S2 + MLN head. The head starts from S2 + MLN's
# weights (its token projection and voxel embedding from scratch) at 1e-4, as v1; its losses ramp in over 2000 steps,
# while the refiner, trained from scratch beside it, starts to give voxels. 25%, 6 epochs, against r1 (VPQ 9.5, OccSTQ
# 19.9), step 0 and design 2.
_base_ = ['./e2e0_refiner_joint.py']

model = dict(
    freeze_instance_head=False,
    instance_head=dict(type='DenseTubeHead', bev_dims=128, token_stride=4, loss_ramp_iters=2000))
optimizer = dict(paramwise_cfg=dict(custom_keys={'instance_head': dict(lr_mult=0.5)}))
