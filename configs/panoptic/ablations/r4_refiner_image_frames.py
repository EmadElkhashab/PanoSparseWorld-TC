# r4 (29 Oct): r3 with the spread of every voxel's image features over the views of the last 8 frames (VoxelRefiner
# image_frames: the 7 earlier frames' views project from the current ego frame, so a static surface looks alike from every
# earlier camera position while the free space in front of it does not). Targets the 1-voxel shell of false-positive
# object voxels around true objects, which costs 11 VPQ even with perfect grouping (full val, 25% refiner, baselines.py ub
# --shell 1.8) and which one view cannot see. 25% / 6 epochs from S2 + MLN as r1-r3, on GPUs 1 and 2 (batch 2) as r2, r3.
_base_ = ['./r3_refiner_image.py']

model = dict(voxel_refiner=dict(image_frames=8))
