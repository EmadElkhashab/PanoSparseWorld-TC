# Design 2 again (2 Nov), with the refiner kept to its own losses, as d2 for design 1. f1's field losses cost the refiner
# against step 0, the same joint training without them: 2.8 points of coverable objects at 0 s, 2.1 of perfect-grouping
# VPQ and 2.1 of stuff PQ, while its grouping reached 65% of its perfect-grouping VPQ, as r1's tuned rules do. Here the
# head reads the refiner's outputs detached, so the refiner trains as in step 0 and the fields learn on its features.
# IDs also carry over a frame that misses the object's centre (max_gap): f1's ID switches (2.4% of the true tracks) did
# not fall with a wider matching radius.
_base_ = ['./f1_instance_fields.py']

model = dict(instance_head=dict(refiner_grad=0.0, test_cfg=dict(max_gap=1)))
