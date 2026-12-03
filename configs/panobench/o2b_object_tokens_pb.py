# Design 3 end to end (../panoptic/ablations/o2b_object_tokens.py: step 0's model, the object tokens claiming the refined
# voxels) on PanoBench (docs/panoptic_plan.md, section 0, step 4), from the detector retrained there (o1b-pb,
# o1b_object_tokens_det_pb.py: mAP 35.7 on the first 1000 val samples). The box targets carry PanoBench's IDs
# (tools/panoptic/gen_object_targets.py --pb-root), so a token's mask target is its object's voxels without matching.
# 25%, 6 epochs, against r1 on PanoBench (r1_voxel_refiner_pb.py), as on Occ3D.
_base_ = ['./e2e0_refiner_joint_pb.py']

pb_root = 'data/panobench/canonical_occ/panobench_nuscenes/vs_0.4/'
box_root = 'data/panobench/object_targets/vs_0.4/'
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
    freeze_instance_head=False,
    instance_head=dict(_delete_=True, type='ObjectTokenHead', num_queries=600, embed_dims=256, num_layers=6,
                       pc_range=point_cloud_range, masks=True, refiner_grad=0.0))
meta_keys = ('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp',
             'ego2lidar', 'lidar2cam', 'intrinsics', 'extrinsics')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=num_frames - 1),
    dict(type='LoadOccFromFile', occ_root=pb_root, future_frames=future_frames, with_instances=True,
         with_boxes=True, label_format='panobench', box_root=box_root),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='DefaultFormatBundle3D', class_names=object_names, with_label=False),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'mask_camera', 'fut2cur', 'fut_list',
                                 'gt_boxes'], meta_keys=meta_keys)
]
data = dict(train=dict(pipeline=train_pipeline))
# the tokens at 1e-4, their sampling offsets at 1e-5, as in o2 (custom keys match by substring, the longest first)
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'instance_head': dict(lr_mult=0.5),
    **{f'instance_head.layers.{i}.sampling_offset': dict(lr_mult=0.05) for i in range(6)}}))
load_from = 'work_dirs/panobench/o1b-pb/epoch_6.pth'
