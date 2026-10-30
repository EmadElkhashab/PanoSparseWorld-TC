# The single-class-anchor model decoded as it was trained to be scored until 22 Oct: a point is kept when one
# class score (occupancy x its anchor's class probability) passes the threshold. For comparison with the
# occupancy decoding that sw-tc-pano-proto.py now uses (epoch 7: trunk mIoU 15.8 against 20.1 at 0 s).
_base_ = ['../sw-tc-pano-proto.py']

model = dict(
    test_cfg=dict(pts=dict(occupancy=None)),
    pts_bbox_head=dict(instance_tokens=dict(test_cfg=dict(occupancy=None))))
