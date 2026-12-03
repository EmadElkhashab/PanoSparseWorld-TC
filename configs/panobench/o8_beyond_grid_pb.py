# Design 8, tokens beyond the grid (14 Nov 08:06; approved by the user on 14 Nov; docs/panoptic_plan.md, section 0b): design 6
# (o6, the object canvas) whose object tokens also detect the objects out to 56 m at 0 s, so that a token holds an
# object that enters the grid in a later frame (models/panoptic/object_token_head.py, det_range, ring_queries).
# Why: a quarter of the objects at 3 s are not in the 0 s labels, and the token models find 0.8% of them (r1's tube
# queries 5.0%); 54 / 42 / 33% of the vehicles that enter at 1 / 2 / 3 s were annotated 40 to 56 m away at 0 s
# (tools/panoptic/analysis/moving_breakdown.py --entering, entering_check.py). The box targets beyond the grid exist
# (17% as many between 40 and 56 m as in the grid, on the training samples).
# 200 more tokens start in the ring between the grid and 56 m; the grid's 600 keep their start boxes. Everything else
# is o6's: start (o1b-pb), data (25%), schedule, seed, the one-GPU recipe and decoding.
_base_ = ['./o6_object_canvas_pb.py']

model = dict(instance_head=dict(det_range=56.0, ring_queries=200))
