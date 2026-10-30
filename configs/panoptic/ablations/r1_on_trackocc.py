# The voxel refiner (r1_voxel_refiner.py, trained on the frozen trunk without any head) on TrackOcc on all the data
# (sw-tc-pano-s2-trackocc.py, VPQ 6.42), inference only, from a combined checkpoint (work_dirs/init/s2-trackocc-r1.pth,
# 28 Oct): is the refiner's gain (S2 + MLN: 6.49 -> 8.2) independent of the head?
_base_ = ['../sw-tc-pano-s2-trackocc.py']

model = dict(
    voxel_refiner=dict(
        type='VoxelRefiner', num_classes=17, embed_dims=256, feat_dims=8, hidden=128, grid=[200, 200, 16],
        class_weights=[1.16, 1.15, 1.17, 1.14, 1.01, 1.16, 1.17, 1.15, 1.17, 1.14, 1.11, 0.55, 1.12, 0.81, 0.78, 0.66, 0.64],
        test_cfg=dict(occ_thr=0.5)))
load_from = 'work_dirs/init/s2-trackocc-r1.pth'
