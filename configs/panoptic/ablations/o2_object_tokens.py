# Design 3, SW-PanoObjects, milestone 2 (docs/panoptic_plan.md, 2 Nov): step 0's end-to-end model (trunk at S3's rates,
# the refiner trained with it) with the object tokens in place of the frozen tube head. The tokens are milestone 1's
# detector (o1, trained on the frozen S2 + MLN trunk), and now also claim the refined voxels through box-shaped soft masks
# and give them their classes (models/panoptic/object_token_head.py, masks=True). The refiner keeps to its own losses
# (refiner_grad 0, as d2 and f2) and the trunk's image features get no gradient from the tokens. 25%, 6 epochs, against
# r1 (VPQ 9.5, OccSTQ 19.9), step 0 (9.5, 20.1), design 2 (f1 8.5, f2) and design 1 (d2 7.9). o1's checkpoint holds the
# S2 + MLN trunk and the tokens; the refiner starts from scratch, as in step 0.
_base_ = ['./e2e0_refiner_joint.py']

pano_root = 'data/nuscenes/occ3d_panoptic_tc/'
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
    freeze_instance_head=False,
    instance_head=dict(_delete_=True, type='ObjectTokenHead', num_queries=600, embed_dims=256, num_layers=6,
                       pc_range=point_cloud_range, masks=True, refiner_grad=0.0))

meta_keys = ('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp',
             'ego2lidar', 'lidar2cam', 'intrinsics', 'extrinsics')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1),
    dict(type='LoadOccFromFile', occ_root=pano_root, future_frames=future_frames, with_instances=True,
         with_boxes=True),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='DefaultFormatBundle3D', class_names=object_names, with_label=False),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'mask_camera', 'fut2cur', 'fut_list',
                                 'gt_boxes'], meta_keys=meta_keys)
]
data = dict(train=dict(pipeline=train_pipeline))

# the tokens at 1e-4, their sampling offsets at 1e-5 as in o1 (custom keys match by substring, the longest first, so
# step 0's 'sampling_offset' for the trunk would otherwise take them too)
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'instance_head': dict(lr_mult=0.5),
    **{f'instance_head.layers.{i}.sampling_offset': dict(lr_mult=0.05) for i in range(6)}}))
load_from = 'work_dirs/o1-object-tokens-det/epoch_6.pth'
