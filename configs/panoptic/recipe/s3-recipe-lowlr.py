# Learning rates of the trunk 10x lower than in S3: forecaster and neck 2e-6 (S3: 2e-5 and 1e-4),
# sampling offsets 1e-6; the branch stays at 1e-4. Full instance gradients into the trunk.
_base_ = ['./s3-recipe-base.py']

optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.02),
    'img_neck': dict(lr_mult=0.02),
    'sampling_offset': dict(lr_mult=0.01)}))
