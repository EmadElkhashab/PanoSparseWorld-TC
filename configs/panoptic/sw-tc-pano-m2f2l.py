# Mask2Former inside the trunk, masks in two levels (docs/panoptic_plan.md, 19 Oct): m2f's instance
# tokens, but each predicts per frame a mask over the anchors (which hold any of its object's points),
# which steers its next attention step, and a mask over the points of its top 16 anchors, supervised
# on all of them (models/panoptic/two_level_tokens.py). On the frozen trunk an object's points lie in
# about 5 anchors, and the top 8 hold 99% of them. Everything else as m2f, so it compares with m2f
# and A5 (VPQ 5.6).
_base_ = ['./sw-tc-pano-m2f.py']

model = dict(pts_bbox_head=dict(instance_tokens=dict(
    type='TwoLevelTokens',
    top_anchors=16,
    anchor_thr=0.5,
    anchor_mask_weight=5.0,
    anchor_dice_weight=5.0)))
