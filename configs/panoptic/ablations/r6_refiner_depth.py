# r6 (31 Oct): r5 with a depth head beside its 2D class head (VoxelRefiner depth_bins: 112 bins of 0.5 m over 1-57 m
# along the camera axis and one for no surface in range), trained on the depths of the labels rendered into the views
# (RenderOccLabels2D with_depth: the nearest camera-visible labelled voxel per cell, as gt_seg_2d) with
# image_depth_weight. Every voxel then reads, from the views that see it, the probability that the first surface on its
# ray lies at its depth, beyond it (the voxel is visible free space) or in front of it (hidden), and the 2D class
# probabilities weighted by the first. The lever: the best model's segments with only their true object's voxels would
# reach VPQ 23.95 instead of 10.15 (full val), the extra voxels are mostly free in the labels and lie mostly toward the
# ego, and neither the refiner's confidence nor the prediction's shape picks them out (learned trimming: AUC 0.69); r3-r5
# sampled the views at every voxel of a ray alike. 25% / 6 epochs from S2 + MLN as r1-r5, on GPUs 1 and 2 (batch 2).
_base_ = ['./r5_refiner_image_head.py']

model = dict(voxel_refiner=dict(depth_bins=112, depth_range=(1.0, 57.0), image_depth_weight=1.0))

class_names = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle',
               'pedestrian', 'traffic_cone']
ida_aug_conf = dict(resize_lim=(0.38, 0.55), final_dim=(256, 704), bot_pct_lim=(0.0, 0.0), rot_lim=(0.0, 0.0),
                    H=900, W=1600, rand_flip=True)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=7),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='LoadOccFromFile', occ_root='data/nuscenes/occ3d_panoptic_tc/', future_frames=[0, 2, 4, 6],
         with_instances=True),
    dict(type='ObjectRangeFilter', point_cloud_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='RenderOccLabels2D', num_views=6, stride=4, with_depth=True),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'mask_camera', 'fut2cur', 'fut_list',
                                 'gt_seg_2d', 'gt_depth_2d'],
         meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp', 'ego2lidar',
                    'lidar2cam', 'intrinsics', 'extrinsics')),
]
data = dict(train=dict(pipeline=train_pipeline))
