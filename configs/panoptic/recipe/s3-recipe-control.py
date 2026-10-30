# Control: the instance losses train the branch but send no gradient into the trunk, so the trunk
# fine-tunes on its semantic loss alone, at S3's learning rates.
_base_ = ['./s3-recipe-base.py']

model = dict(instance_head=dict(trunk_grad_scale=0.0))
