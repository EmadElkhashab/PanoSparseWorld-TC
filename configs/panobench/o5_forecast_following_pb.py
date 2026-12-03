# Design 5, forecast-following tokens (10 Nov; docs/panoptic_plan.md, section 0b): design 4 (shape tokens, o4) plus two
# following layers after the image layers, which correct every token's box in every frame from the refiner's forecast
# there (ObjectTokenHead follow_reach: the refiner's BEV features and the columns' thing and occupancy probabilities on
# an 8 x 8 lattice over the box grown by 1.5 m, then by 0.75 m). On PanoBench a box's precision is what finds its
# object: painting the true boxes with 0.6 / 0.4 / 0.2 m of centre noise finds 42 / 58 / 80% of the objects, and the
# forecast places vehicles better than the tokens (a crude shift of the detected boxes onto the forecast's object
# voxels cut the cars' median centre error from 0.50 to 0.36 m). The masks, the painting and the saved boxes use the
# corrected boxes. Same start (o1b-pb), data (25%) and schedule (6 epochs) as o3 and o4.
# Stop rule: after epoch 2 the corrected boxes must cut the 0 s centre error of the decoder's boxes on the watch
# samples by at least 15% (tools/panoptic/eval_boxes.py prints both).
_base_ = ['./o4_shape_tokens_pb.py']

model = dict(instance_head=dict(follow_reach=(1.5, 0.75)))
