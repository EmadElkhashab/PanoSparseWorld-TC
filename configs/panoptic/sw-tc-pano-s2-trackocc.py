# A8 (the TrackOcc head) on all the data, as S2 + MLN is A5 on all the data: 12 epochs from A8's final checkpoint
# (--override load_from=work_dirs/a8-trackocc/epoch_6.pth), trunk frozen. Compares with S2 + MLN (VPQ 6.5). At 25%,
# A8 reached VPQ 5.7 against A5's 5.6, with AP 28.2 against about 26 at 0 s (docs/panoptic_plan.md, 26 Oct).
_base_ = ['./ablations/a8_trackocc.py']

data = dict(train=dict(load_interval=1))
total_epochs = 12
