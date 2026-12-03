# Design 7, moving tokens, on the best model, design 6 (12 Nov, the user's motion idea; docs/panoptic_plan.md, section
# 0b, "Motion"): o6 with the tokens' boxes moving from frame to frame (o7_motion_tokens_pb.py: a moving logit and a
# step per frame in the box's own frame; standing tokens keep their box), and with the canvas telling the second
# stage about the motion: on a drawn box how far its token has come since 0 s, and on the cells where a token stood
# at 0 s that it has left (models/panoptic/object_canvas.py, motion=True). The forecast loses moving objects far
# faster than standing ones (section 4, RQ3 baseline: by 3 s 24% of their voxels are still occupied, against 53%),
# and where a moving token stood is known far better than where it goes.
# Everything else is o6's, the control this run is read against: the same start (o1b-pb), data (25%), schedule (6
# epochs), seed, one-GPU recipe and decoding.
_base_ = ['./o6_object_canvas_pb.py']

model = dict(instance_head=dict(motion=True, frame_dt=1.0, moving_speed=0.5, moving_weight=0.5),
             canvas_stage=dict(motion=True, moved_thr=1.0))
