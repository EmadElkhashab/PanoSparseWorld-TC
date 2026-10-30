# Stage 1 (docs/panoptic_plan.md, WP4): the tube-query instance branch over the 4 forecast
# frames (0, 1, 2, 3 s), trunk frozen, 25% of the training samples (every 4th). Starts from the
# released SparseWorld-TC-Small weights. Inputs stay camera images plus the ego trajectory.
# The trunk must run with the frame set it was trained on: with future_frames = [0] alone its
# 0 s stuff PQ falls from 26.8 to 15.5, so there is no current-frame-only stage.
_base_ = ['../sw-tc.py']

pano_root = 'data/nuscenes/occ3d_panoptic_tc/'   # Occ3D labels + instance IDs (tools/panoptic)
future_frames = [0, 2, 4, 6]
num_frames = 8
point_cloud_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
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
    type='SparseWorldPanoptic',
    freeze_trunk=True,
    pts_bbox_head=dict(future_frames=future_frames, transformer=dict(future_frames=future_frames)),
    instance_head=dict(
        type='TubeQueryHead',
        num_queries=200,
        num_classes=10,
        embed_dims=256,
        num_layers=6,
        num_heads=8,
        ffn_dims=2048,
        pc_range=point_cloud_range,
        num_points=12544,
        max_target_dist=0.6,
        test_cfg=dict(score_thr=0.5, mask_thr=0.5, overlap_thr=0.5, merge='query')))

meta_keys = ('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp',
             'ego2lidar', 'lidar2cam', 'intrinsics', 'extrinsics')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='LoadOccFromFile', occ_root=pano_root, future_frames=future_frames, with_instances=True),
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
    dict(type='LoadOccFromFile', occ_root=pano_root, future_frames=future_frames, pred_traj=False),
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
data = dict(
    train=dict(future_frames=future_frames, pipeline=train_pipeline, load_interval=4),
    val=dict(future_frames=future_frames, pipeline=test_pipeline),
    test=dict(future_frames=future_frames, pipeline=test_pipeline))

optimizer = dict(lr=1e-4, weight_decay=0.05)
optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))   # DETR-style clipping for the new decoder
total_epochs = 6
batch_size = 3                                      # one sample per GPU on hpcgpu10's three TITAN RTX
load_from = 'configs/sw-tc-small.pth'
revise_keys = None
checkpoint_config = dict(interval=1, max_keep_ckpts=3)
