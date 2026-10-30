# Hybrid, WP5c, with the trunk frozen (A7c, docs/panoptic_plan.md). With the trunk trainable, the
# object anchors' instance gradients drift the forecast through the layers they share with the scene
# anchors, whether or not the scene inputs are detached (the WP5b rerun stopped at mIoU 22.5 after
# one epoch, 15 Oct). Here the trunk's weights stay frozen; only the object anchors' start points and
# features and the branch train. The forecast stays the released one, and the run compares directly
# with S1 (same data, epochs and frozen trunk).
_base_ = ['./sw-tc-pano-qhyb.py']

model = dict(freeze_trunk=True, train_obj_anchors=True)
