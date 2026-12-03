# Design 5 on design 3 (10 Nov; docs/panoptic_plan.md, section 0b): o3 (object tokens with the learned assignment) plus
# the two following layers of o5_forecast_following_pb.py, without design 4's shape term, quality head and learned
# painting. For the case that design 4 does not beat o3 decoded with the hand paint rule (work_dirs/queues/pb_o5.sh
# decides by the dev scenes): the corrected boxes then serve the hand rule, which paints the tokens' own boxes
# (test_cfg box_paint; on o3: VPQ 12.02 / OccSTQ 21.59 on PanoBench's set against r1's 10.91 / 20.89).
_base_ = ['./o3_object_tokens_assign_pb.py']

model = dict(instance_head=dict(
    follow_reach=(1.5, 0.75),
    test_cfg=dict(claim='thing', rank='mask', box_paint=dict(score=0.5, complete_below=4.0, grow=0.2))))
