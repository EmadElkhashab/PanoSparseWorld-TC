# r5 (29 Oct): r3 with a 2D head on the current views before the voxels sample them (VoxelRefiner image_head: two 3x3
# conv layers on FPN level 0), trained on the labels rendered into the views (RenderOccLabels2D: the camera-visible
# labelled voxels of the current frame, nearest per cell at stride 4) with image_seg_weight; its 17 class probabilities
# are sampled at every voxel beside the 16 projected features. The lever: with the head's IDs, true classes on the
# object voxels the refiner calls stuff, plus components on the object voxels left without an ID, give VPQ 14.4 instead
# of 9.5 on the 25% refiner's full-val output (+1.5 per quarter of the objects fixed), and the stuff they get is mostly
# manmade. 25% / 6 epochs from S2 + MLN as r1-r4, on GPUs 1 and 2 (batch 2).
_base_ = ['./r3_refiner_image.py']

model = dict(voxel_refiner=dict(image_head=128, image_seg_weight=1.0))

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
    dict(type='RenderOccLabels2D', num_views=6, stride=4),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'mask_camera', 'fut2cur', 'fut_list',
                                 'gt_seg_2d'],
         meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp', 'ego2lidar',
                    'lidar2cam', 'intrinsics', 'extrinsics')),
]
data = dict(train=dict(pipeline=train_pipeline))
