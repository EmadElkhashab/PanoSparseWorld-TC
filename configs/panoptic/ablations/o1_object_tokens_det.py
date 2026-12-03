# Design 3, SW-PanoObjects, milestone 1 (docs/panoptic_plan.md, 2 Nov): the object tokens' detector alone on the frozen
# trunk (models/panoptic/object_token_head.py: 600 box tokens, 6 layers of SparseBEV's kind, the trunk's anchors at 0 s,
# future boxes under the ego plan), against the gate mAP >= 0.30 at 0 s (tools/panoptic/eval_boxes.py). The trunk is
# S2 + MLN's, which r1, step 0 and designs 1-2 start from; its tube head is replaced. The box targets come from
# tools/panoptic/gen_object_targets.py beside the labels (targets only). The voxels keep the trunk's output. 25%, 6
# epochs, one sample per step on one GPU (beside f2's training; 0.55 s per step and 4.6 GB in the smoke run).
_base_ = ['../sw-tc-pano-s2-mln.py']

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
    freeze_trunk=True,
    instance_head=dict(_delete_=True, type='ObjectTokenHead', num_queries=600, embed_dims=256, num_layers=6,
                       pc_range=point_cloud_range))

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
data = dict(train=dict(pipeline=train_pipeline, load_interval=4))

optimizer = dict(lr=1e-4)
total_epochs = 6
batch_size = 1
load_from = 'work_dirs/s2-mln/epoch_12.pth'
# the checkpoint's tube head shares parameter names (anchor_pos, ...) with the tokens: keep it out of them
revise_keys = [(r'^module\.', ''), (r'^instance_head\.', 'tube_head_unused.')]
