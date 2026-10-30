# Idea 2, step 1 (docs/panoptic_plan.md, 27 Oct): a learned voxel decoder (VoxelRefiner) on the main model. The trunk and
# the tube head (S2 + MLN, VPQ 6.49) stay frozen; the refiner reads the trunk's final points of every frame, predicts each
# voxel's occupancy and class, and post-processes the head's panoptic output (drops voxels it calls free, adds voxels
# with a neighbouring ID). It targets the 27.1% of objects at 0 s that the forecast misses by about one voxel. 25% of the
# samples, 6 epochs. Class weights: the square root of ENet weights from 303 training label files (camera mask).
_base_ = ['../sw-tc-pano-s2-mln.py']

model = dict(
    freeze_instance_head=True,
    voxel_refiner=dict(
        type='VoxelRefiner', num_classes=17, embed_dims=256, feat_dims=8, hidden=128, grid=[200, 200, 16],
        class_weights=[1.16, 1.15, 1.17, 1.14, 1.01, 1.16, 1.17, 1.15, 1.17, 1.14, 1.11, 0.55, 1.12, 0.81, 0.78, 0.66, 0.64],
        test_cfg=dict(occ_thr=0.4, fill_iters=3, fill_kept=True, fill_same_class=True, trim_stuff=True)))
# test_cfg tuned 28 Oct on the first 1000 val samples (VPQ 5.5 as trained -> 6.4; occ_thr 0.3 gave 6.5 but cost 1 IoU and
# more bloat): ID growth over 3 voxels claims most of the covered but unclaimed objects, and occ_thr 0.4 covers more.
# fill_same_class and trim_stuff (28 Oct, same samples): 6.4 -> 6.7, less bloat (9.4 -> 9.0% of the objects at 0 s)
data = dict(train=dict(load_interval=4))
optimizer = dict(lr=2e-4)
total_epochs = 6
load_from = 'work_dirs/s2-mln/epoch_12.pth'
