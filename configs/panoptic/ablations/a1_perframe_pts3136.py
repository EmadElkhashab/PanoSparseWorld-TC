# A1 control (RQ2, docs/panoptic_plan.md): per-frame queries at the tube head's point budget. The mask
# losses sample num_points // T points per frame: 12,544 / 4 = 3,136 for the tube head (S1), but all
# 12,544 for the per-frame head, which decodes one frame at a time. This run gives it 3,136 too.
_base_ = ['./a1_perframe.py']

model = dict(instance_head=dict(num_points=3136))
