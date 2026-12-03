# Design 6, the object canvas (11 Nov; docs/panoptic_plan.md, section 0b): design 3 (o3) with a second stage of the
# refiner that reads a canvas of the tokens' boxes in every frame and corrects the occupancy and class logits
# (models/panoptic/object_canvas.py), trained with the rest of the model. Its test on a frozen o3 (o6t) held on the
# dev scenes: the canvas raised the objects' IoU by 0.96 and the VPQ under perfect grouping by 1.50 over a second
# stage without it.
# The trunk, the refiner and the tokens train as in o3. The stage reads the refiner's features and logits detached,
# beside the canvas of the tokens' current boxes (drawn without a gradient), and trains on the refiner's losses. The
# tokens' masks train on the corrected forecast's voxels and claim them at test time.
# The canvas holds the boxes, classes and existence, as in the test; the tokens' features are left out of it, so
# that what this run gains over its controls is the tested part's.
# Controls with the same recipe and decoding: o3c (no second stage) and o6c (a second stage without the canvas).
# Same start (o1b-pb), data (25%), schedule (6 epochs) and seed as o3; decoded as o3c (thing claims ranked by mask,
# then the hand paint rule).
_base_ = ['./o3_object_tokens_assign_pb.py']

model = dict(
    instance_head=dict(
        test_cfg=dict(claim='thing', rank='mask', box_paint=dict(score=0.5, complete_below=4.0, grow=0.2))),
    canvas_stage=dict(type='CanvasStage', num_classes=17, num_things=10, bev_dims=128, hidden=128, blocks=3,
                      grid=[200, 200, 16], pc_range=[-40.0, -40.0, -2.0, 40.0, 40.0, 4.4], arms=('canvas',),
                      score_thr=0.1, exist_thr=0.3, test_arm='canvas'))
