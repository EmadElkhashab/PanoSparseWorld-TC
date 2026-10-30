# Idea 2, step 2 (docs/panoptic_plan.md, 28 Oct): the tube head's masks over the refined voxels (VoxelMaskHead). The trunk
# and the trained voxel refiner (r1_voxel_refiner.py, epoch 6) stay frozen; the head starts from S2 + MLN's weights (in
# the refiner's checkpoint) and trains its new voxel embedding with everything else. At inference the refined voxels
# (occ_thr 0.4) replace the trunk's before the head assigns IDs, so each voxel's own mask decides its ID. 25% of the
# samples, 6 epochs; compares with the refiner's post-processing of S2 + MLN (VPQ 8.2 as trained).
_base_ = ['./r1_voxel_refiner.py']

model = dict(
    freeze_instance_head=False,
    freeze_refiner=True,
    instance_head=dict(type='VoxelMaskHead', bev_dims=128))
optimizer = dict(lr=1e-4)
load_from = 'work_dirs/r1-voxel-refiner/epoch_6.pth'
