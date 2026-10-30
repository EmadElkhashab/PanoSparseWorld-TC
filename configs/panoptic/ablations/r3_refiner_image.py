# r3 (29 Oct): r1 with the current frame's images at every voxel (VoxelRefiner image_dims: FPN level 0, stride 4, reduced
# to 16 channels per height, averaged over the cameras that see the voxel, plus the frame's time). Object semantics are
# the largest lever left: on the 25% refiner's voxels a head that only groups them reaches VPQ 14.4 with the refined
# classes and 31.8 with perfect ones (full val, baselines.py ub --shell 1.8 --fp-segments [--relabel]), and the refiner's
# only fine-grained input was the trunk's per-point class probabilities. 25% / 6 epochs from S2 + MLN as r1, on GPUs 1
# and 2 (batch 2) as r2.
_base_ = ['./r1_voxel_refiner.py']

model = dict(voxel_refiner=dict(image_dims=16, image_level=0))
