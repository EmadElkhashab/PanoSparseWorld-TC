# WP5b with the trunk frozen (A7b, docs/panoptic_plan.md): as sw-tc-pano-qhyb-frozen.py, without the
# tube decoder. Only the object anchors' start points and features and the 0.42M branch train.
_base_ = ['./sw-tc-pano-qobj.py']

model = dict(freeze_trunk=True, train_obj_anchors=True)
