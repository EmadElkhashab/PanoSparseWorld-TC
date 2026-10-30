# Stage 2 (docs/panoptic_plan.md, WP4): S1 on all training samples. Start the branch from S1 with
#   --override load_from=<S1 work dir>/latest.pth
_base_ = ['./sw-tc-pano-s1.py']

data = dict(train=dict(load_interval=1))
total_epochs = 12
