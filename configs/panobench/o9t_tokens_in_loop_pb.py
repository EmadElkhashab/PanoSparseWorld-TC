# Design 9t, the object tokens in lockstep with SparseWorld-TC's loop (18 Nov; the supervisor's note to train the
# add-ons within the trunk's internal anchor-refinement iterations; docs/panoptic_plan.md, section 0b). Design 6 (o6)
# whose token layer l reads the anchors of the trunk's layer l (both loops have 6 layers; today every token layer reads
# the last), and whose token losses reach those layers' anchor features (anchor_grad 1; the points get none), so the
# loop's every iteration is trained by the object task (models/panoptic/object_token_head.py, anchor_loop,
# anchor_grad). Everything else is o6's: start (o1b-pb), data (25%), schedule, seed, the one-GPU recipe and decoding.
_base_ = ['./o6_object_canvas_pb.py']

model = dict(instance_head=dict(anchor_loop=True, anchor_grad=1.0))
