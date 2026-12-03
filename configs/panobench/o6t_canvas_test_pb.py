# Design 6's test (11 Nov; docs/panoptic_plan.md, section 0b): does the dense forecast improve when it sees the object
# tokens' boxes? o3-pb's model is frozen whole (trunk, refiner, tokens). A second stage of the refiner
# (models/panoptic/object_canvas.py) reads the refiner's BEV features beside a canvas of the tokens' boxes in every
# frame and corrects the occupancy and class logits, from a zero start. Two copies train on the same steps: arm
# 'canvas' reads the canvas, arm 'ctrl' reads zeros in its place, so the canvas's gain is 'canvas' over 'ctrl', not a
# second stage's or six more epochs'. Same data (25%) and schedule (6 epochs, lr 2e-4) as r1 and o3.
# At test time the head decodes as o3's reported claims (thing claims ranked by mask) on the arm named by its
# test_cfg canvas_arm ('canvas', 'ctrl', or None for o3's own forecast); the default is 'canvas'.
_base_ = ['./o3_object_tokens_assign_pb.py']

model = dict(
    freeze_trunk=True, freeze_refiner=True, freeze_instance_head=True,
    instance_head=dict(test_cfg=dict(claim='thing', rank='mask')),
    canvas_stage=dict(type='CanvasStage', num_classes=17, num_things=10, bev_dims=128, hidden=128, blocks=3,
                      grid=[200, 200, 16], pc_range=[-40.0, -40.0, -2.0, 40.0, 40.0, 4.4], arms=('canvas', 'ctrl'),
                      score_thr=0.1, exist_thr=0.3, test_arm='canvas'))
total_epochs = 6
load_from = 'work_dirs/panobench/o3-pb/epoch_6.pth'
