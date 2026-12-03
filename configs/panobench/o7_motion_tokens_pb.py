# Design 7, moving tokens, on the end-to-end design 3 (12 Nov, the user's motion idea; docs/panoptic_plan.md, section
# 0b, "Motion"): the object tokens' boxes move from frame to frame. In place of an offset from 0 s per future frame,
# the head gives one moving logit per token and one step per frame in the box's own frame (metres along its length,
# along its width and up, and a turn); a frame's box is the frame before's moved by its step, the first step starts
# from the token's velocity and each later one from the step before. A token the head calls standing keeps its 0 s
# box in every frame (models/panoptic/object_token_head.py, motion=True).
# Why (dev scenes, design 3's tokens, tools/panoptic/analysis/motion_check.py): the forecast head moves standing
# vehicles by 0.07 / 0.16 / 0.25 m at 1 / 2 / 3 s where keeping the box is right; moving vehicles go along their
# heading (6.35 m per second along it, 0.27 m across); and the head's offset at 1 s is further from the truth than
# the token's own velocity (2.47 against 2.17 m).
# Everything else is o3c's, the control this run is read against: the same start (o1b-pb), data (25%), schedule (6
# epochs), seed, one-GPU recipe and decoding (thing claims ranked by mask, then the hand paint rule).
_base_ = ['./o3c_design3_control_pb.py']

model = dict(instance_head=dict(motion=True, frame_dt=1.0, moving_speed=0.5, moving_weight=0.5))
