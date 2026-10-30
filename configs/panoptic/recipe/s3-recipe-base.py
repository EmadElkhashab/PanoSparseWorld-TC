# Recipe tests for joint fine-tuning (docs/panoptic_plan.md, 13 Oct). S3 collapsed the forecast
# (val mIoU 27 -> 6 after one epoch; losses rose after about 2,000-3,000 steps). Each test is S3's
# setup from S2's final checkpoint on one GPU (batch 1), with a constant learning rate after the
# warm-up and one pass over every 9th training sample (3,126 steps).
_base_ = ['../sw-tc-pano-s3.py']

# the first S3 attempt's rates (forecaster 2e-5, neck 1e-4, sampling offsets 1e-5), which the S3
# config no longer uses; no ramp, as in that attempt (its ramp counter came from S2's checkpoint);
# the instance gradient reaches the trunk through all three inputs of the branch, as it did then
model = dict(instance_head=dict(loss_ramp_iters=0, trunk_grad_inputs=('feat', 'pts', 'sem')))
optimizer = dict(paramwise_cfg=dict(custom_keys={
    'pts_bbox_head': dict(lr_mult=0.2),
    'img_neck': dict(lr_mult=1.0),
    'sampling_offset': dict(lr_mult=0.1)}))
data = dict(train=dict(load_interval=9))
batch_size = 1
total_epochs = 1
lr_config = dict(_delete_=True, policy='fixed', warmup='linear', warmup_iters=500, warmup_ratio=1.0 / 3)
load_from = 'work_dirs/s2/epoch_12.pth'
checkpoint_config = dict(interval=1, max_keep_ckpts=1)
log_config = dict(interval=1, hooks=[dict(type='TextLoggerHook', interval=50, reset_flag=True)])
