# Control for design 6 (11 Nov; docs/panoptic_plan.md, section 0b): o6 with a second stage that reads zeros in place
# of the canvas (arm 'ctrl'). The same parameters, losses, recipe and decoding; what o6 gains over this run is the
# canvas's, not a second stage's.
_base_ = ['./o6_object_canvas_pb.py']

model = dict(canvas_stage=dict(arms=('ctrl',), test_arm='ctrl'))
