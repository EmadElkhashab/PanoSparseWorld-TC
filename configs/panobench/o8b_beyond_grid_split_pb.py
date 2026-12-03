# Design 8b, tokens beyond the grid with the matching split (15 Nov; docs/panoptic_plan.md, section 0b): design 8 (o8)
# whose grid tokens match only the targets in the grid at 0 s and whose 200 ring tokens only the targets beyond it
# (models/panoptic/object_token_head.py, ring_split). Why: o8 matched every token to every target and traded VPQ for
# OccSTQ against design 6 (11.92 / 22.61 against 12.31 / 22.22), and 0.27 of its 0.39 VPQ loss stayed with the ring
# tokens left out at test time, so the grid's tokens trained worse. Split, the grid's tokens train on design 6's
# targets and the ring's tokens alone on the objects beyond the grid. Everything else is o8's.
_base_ = ['./o8_beyond_grid_pb.py']

model = dict(instance_head=dict(ring_split=True))
