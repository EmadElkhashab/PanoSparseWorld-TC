# R4: the first S3 attempt's rates at its batch (3 GPUs, one sample each), but the instance loss
# reaches the trunk only through the anchor features: the point positions and semantic scores the
# branch reads are detached. The first attempt's semantic loss had jumped by step 3,000; this runs
# 3,126 steps (every 3rd training sample).
_base_ = ['./s3-recipe-base.py']

model = dict(instance_head=dict(trunk_grad_inputs=('feat',)))
data = dict(train=dict(load_interval=3))
batch_size = 3
