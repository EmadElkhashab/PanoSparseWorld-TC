# C2 probe (docs/panoptic_plan.md, WP5): the trunk's own 600 scene anchors as tube queries. After
# every trunk layer each anchor predicts one class for its tube and a mask per frame
# (ObjectAnchorHead(source='scene')); the trunk stays frozen, with S1's data, epochs and rates.
# WP5 goes ahead if the probe's object PQ at 0 s on the first 300 val samples reaches half of S1's.
_base_ = ['./sw-tc-pano-s1.py']

model = dict(instance_head=dict(type='ObjectAnchorHead', source='scene', num_queries=600))
