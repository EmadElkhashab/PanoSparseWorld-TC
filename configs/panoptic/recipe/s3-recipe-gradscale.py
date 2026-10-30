# S3's learning rates, but the instance-loss gradients reaching the trunk are scaled by 0.1.
_base_ = ['./s3-recipe-base.py']

model = dict(instance_head=dict(trunk_grad_scale=0.1))
