# WP5b rerun (A7b, docs/panoptic_plan.md): as sw-tc-pano-qobj.py, but the instance loss reaches the
# scene anchors only through their features. The scene points and semantic scores that the masks
# read are detached, the fix that stopped S3's collapse (recipe test R4). The object anchors' own
# features and points still train.
_base_ = ['./sw-tc-pano-qobj.py']

model = dict(instance_head=dict(trunk_grad_inputs=('feat',)))
