# The best model (../panoptic/sw-tc-pano-s2-refiner.py: the voxel refiner on all the data, 6 epochs continued from the
# 25% run) on PanoBench (docs/panoptic_plan.md, section 0, step 4). It continues from r1's PanoBench run
# (r1_voxel_refiner_pb.py), whose final checkpoint holds PanoBench's trunk, the main model's head retrained there and the
# refiner.
_base_ = ['./r1_voxel_refiner_pb.py']
data = dict(train=dict(load_interval=1))
total_epochs = 6
load_from = 'work_dirs/panobench/r1-pb/epoch_6.pth'
