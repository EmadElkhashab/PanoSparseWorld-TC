# Control for designs 4 and 5 (11 Nov; docs/panoptic_plan.md, section 0b): design 3 (o3, object tokens with the learned
# assignment) trained again with the recipe o4, o5 and o5b train with, and decoded as o5b is. o3-pb itself trained on
# two GPUs, one sample each; the later designs train on one GPU with gradients accumulated over 2 steps and a warm-up
# of 1000 steps (work_dirs/queues/pb_o3c.sh passes the same overrides as o5_run.sh). So this is o5b without its
# following layers: the same start (o1b-pb), data (25%), schedule (6 epochs), seed and test-time decoding (thing claims
# ranked by mask, then the hand paint rule). o5b against this run is what the following layers add; this run against
# o3-pb is how far the scores move between two trainings of the same design.
_base_ = ['./o3_object_tokens_assign_pb.py']

model = dict(instance_head=dict(
    test_cfg=dict(claim='thing', rank='mask', box_paint=dict(score=0.5, complete_below=4.0, grow=0.2))))
