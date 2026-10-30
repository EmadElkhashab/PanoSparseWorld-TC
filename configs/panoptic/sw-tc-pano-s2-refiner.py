# The voxel refiner on all the data (28 Oct, docs/panoptic_plan.md): 6 epochs continued from the 25% run's final checkpoint
# (--override load_from=work_dirs/r1-voxel-refiner/epoch_6.pth, which holds the trunk, the frozen S2 + MLN head and the
# refiner). At 25% it plateaued from epoch 4 (300 samples) and reached VPQ 8.2 on full val on both S2 + MLN and TrackOcc.
_base_ = ['./ablations/r1_voxel_refiner.py']

data = dict(train=dict(load_interval=1))
total_epochs = 6
