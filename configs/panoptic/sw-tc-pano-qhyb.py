# Hybrid, WP5c (A7c, docs/panoptic_plan.md): the 200 object anchors of the WP5b rerun (features-only
# gradient into the scene anchors) initialise a two-layer tube decoder over the scene anchors
# (HybridAnchorTubeHead). Same data, epochs and rates as the WP5b rerun, so both compare with S1.
_base_ = ['./sw-tc-pano-qobj-feat.py']

model = dict(instance_head=dict(type='HybridAnchorTubeHead', num_layers=2))
