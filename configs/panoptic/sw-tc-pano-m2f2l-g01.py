# The two-level masks with a tenth of the instance gradient into the trunk's features (20 Oct). m2f2l
# drifted the forecast more than m2f over its first two epochs (IoU at 0 s 47.7 -> 47.3 against m2f's
# 48.2 -> 48.1 and the released trunk's 48.6; stuff PQ 20.1 -> 19.6), its dense anchor and point losses
# pushing about twice m2f's gradient (norm 81 against 46). Everything else as m2f2l.
_base_ = ['./sw-tc-pano-m2f2l.py']

model = dict(pts_bbox_head=dict(instance_tokens=dict(trunk_grad_scale=0.1)))
