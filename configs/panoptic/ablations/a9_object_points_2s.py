# A9 with two-stage starts (27 Oct, docs/panoptic_plan.md): 150 of the 200 object anchors start where the frozen trunk
# forecasts object points at 0 s (the centroid of the object points of its anchors with the most of them, plus their
# final features through a zero-initialised projection); 50 keep learned starts, for objects the trunk misses. With
# learned starts only (a9_object_points.py), epoch 1 found 0.1% of the objects: the matched anchors began metres away.
_base_ = ['./a9_object_points.py']

model = dict(instance_head=dict(proposals=True, num_learned=50, proposal_thr=0.5,
                                test_cfg=dict(score_thr=0.5, point_thr=0.3, overlap_thr=0.5)))
# point_thr 0.3 (set 27 Oct, during epoch 4): the focal-trained point classifier stays below 0.5 (epochs 1-3 found
# 0.1-0.2% of the objects at 0.5 and 0.7 / 1.7 / 1.9% at 0.3, the best of 0.2 / 0.3 / 0.5 in every sweep)
