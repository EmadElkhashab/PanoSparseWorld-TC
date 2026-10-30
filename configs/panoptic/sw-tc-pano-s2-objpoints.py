# A9 (object anchors that own their points, two-stage starts) on all the data, as S2 + MLN is A5 on all the data:
# 12 epochs from A9's final checkpoint (--override load_from=work_dirs/a9-object-points-2s/epoch_6.pth), trunk frozen.
# At 25% / 6 epochs it learns steadily but slowly (object PQ at 0 s 0.2 / 0.6 / 1.1 over epochs 1-3; A5 4.4 / 4.2 / 5.0),
# so this tests whether a DETR-scale budget closes the gap (decided 27 Oct, docs/panoptic_plan.md).
_base_ = ['./ablations/a9_object_points_2s.py']

data = dict(train=dict(load_interval=1))
total_epochs = 12
