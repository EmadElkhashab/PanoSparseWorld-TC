# S1 control (RQ2, docs/panoptic_plan.md): tube queries at the per-frame head's point budget, 12,544
# points per frame (50,176 over the 4 frames) instead of 3,136, as A1 had.
_base_ = ['../sw-tc-pano-s1.py']

model = dict(instance_head=dict(num_points=50176))
