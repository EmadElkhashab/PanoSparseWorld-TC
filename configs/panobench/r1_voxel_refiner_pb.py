# r1 (../panoptic/ablations/r1_voxel_refiner.py: the image-free voxel refiner on the frozen main model, 25% of the samples,
# 6 epochs) on PanoBench (docs/panoptic_plan.md, section 0, step 3), from the main model retrained on PanoBench
# (sw-tc-pano-s2-mln-pb.py, work_dirs/panobench/s2-mln-pb). The class weights follow r1's recipe on PanoBench's labels:
# the square root of ENet weights, 1 / ln(1.02 + p) with p a class's share of the visible voxels (free included), over
# every 93rd training sample, divided by their mean over classes 1-16 ('others' never occurs). On Occ3D's labels the
# recipe gives r1's weights to within 0.01. The test_cfg is r1's, tuned on Occ3D.
_base_ = ['./sw-tc-pano-s2-mln-pb.py']

model = dict(
    freeze_instance_head=True,
    voxel_refiner=dict(
        type='VoxelRefiner', num_classes=17, embed_dims=256, feat_dims=8, hidden=128, grid=[200, 200, 16],
        pc_range=[-40.0, -40.0, -2.0, 40.0, 40.0, 4.4],
        class_weights=[1.14, 1.12, 1.14, 1.1, 0.9, 1.11, 1.14, 1.12, 1.14, 1.05, 1.03, 0.55, 1.05, 0.82, 0.89, 0.89, 0.95],
        test_cfg=dict(occ_thr=0.4, fill_iters=3, fill_kept=True, fill_same_class=True, trim_stuff=True)))
data = dict(train=dict(load_interval=4))
optimizer = dict(lr=2e-4)
total_epochs = 6
load_from = 'work_dirs/panobench/s2-mln-pb/epoch_6.pth'
