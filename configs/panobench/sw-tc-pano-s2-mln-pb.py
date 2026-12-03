# The main model (S2 + MLN, ../panoptic/sw-tc-pano-s2-mln.py) on PanoBench-nuScenes (3 Nov, docs/panoptic_plan.md):
# PanoBench's grid (0.4 m, z from -2.0 to 4.4 m against Occ3D's -1.0 to 5.4), its labels and per-frame valid masks
# (LoadOccFromFile(label_format='panobench')), and PanoBench's own SparseWorld-TC as the trunk, trained on these labels
# (tools/panoptic/convert_panobench_ckpt.py). Until it is retrained, the tube head is the one trained on our Occ3D labels.
_base_ = ['../panoptic/sw-tc-pano-s2-mln.py']

pb_root = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4/'
future_frames = [0, 2, 4, 6]
num_frames = 8
point_cloud_range = [-40.0, -40.0, -2.0, 40.0, 40.0, 4.4]
object_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
ida_aug_conf = {
    'resize_lim': (0.38, 0.55),
    'final_dim': (256, 704),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 900, 'W': 1600,
    'rand_flip': True,
}

model = dict(
    pts_bbox_head=dict(pc_range=point_cloud_range, transformer=dict(pc_range=point_cloud_range)),
    instance_head=dict(pc_range=point_cloud_range))

meta_keys = ('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp',
             'ego2lidar', 'lidar2cam', 'intrinsics', 'extrinsics')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='LoadOccFromFile', occ_root=pb_root, future_frames=future_frames, with_instances=True,
         label_format='panobench'),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=object_names),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='DefaultFormatBundle3D', class_names=object_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'mask_camera', 'fut2cur', 'fut_list'],
         meta_keys=meta_keys)
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1, test_mode=True),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=False),
    dict(type='LoadOccFromFile', occ_root=pb_root, future_frames=future_frames, pred_traj=False,
         label_format='panobench'),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='DefaultFormatBundle3D', class_names=object_names, with_label=False),
            dict(type='Collect3D', keys=['img', 'fut2cur', 'fut_list'], meta_keys=('box_type_3d',) + meta_keys)
        ])
]
data = dict(train=dict(pipeline=train_pipeline), val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
load_from = 'work_dirs/panobench/s2-mln-pbtrunk.pth'
# training on PanoBench (section 0, step 2): the head from its Occ3D weights, 6 epochs on all the data, GPUs 1 and 2
total_epochs = 6
batch_size = 2
