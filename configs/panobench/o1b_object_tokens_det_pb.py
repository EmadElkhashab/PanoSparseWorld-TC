# Design 3's detector (../panoptic/ablations/o1b_object_tokens_det_all.py: the object tokens alone on the frozen trunk,
# all the data) on PanoBench (docs/panoptic_plan.md, section 0, step 4). On PanoBench's trunk, o1b's tokens score mAP 0.0
# on the first 1000 val samples (33.0 on ours; work_dirs/panobench/o1b_pbtrunk_boxes.log): they read the trunk's image
# features, which PanoBench's own training changed. So they are retrained there from o1b's weights
# (work_dirs/panobench/o1b-pbtrunk.pth: PanoBench's trunk, o1b's tokens with their range reset to PanoBench's grid),
# 6 epochs on all the data, as the main model's head was (sw-tc-pano-s2-mln-pb.py). The box targets carry PanoBench's
# IDs (tools/panoptic/gen_object_targets.py --pb-root); targets only.
_base_ = ['./sw-tc-pano-s2-mln-pb.py']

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
    freeze_trunk=True,
    instance_head=dict(_delete_=True, type='ObjectTokenHead', num_queries=600, embed_dims=256, num_layers=6,
                       pc_range=point_cloud_range))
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
data = dict(train=dict(pipeline=train_pipeline, load_interval=1))
optimizer = dict(lr=1e-4)
total_epochs = 6
batch_size = 2
load_from = 'work_dirs/panobench/o1b-pbtrunk.pth'
revise_keys = [(r'^module\.', '')]
