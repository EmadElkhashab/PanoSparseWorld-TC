# Inference test (19 Oct): the main model with the vote's hole filling off. Thing voxels that no query
# claims (mostly the trunk's padding around objects) stay without an ID instead of taking a
# neighbour's, so instances keep to the voxels their points support.
_base_ = ['../sw-tc-pano-s2-mln.py']

model = dict(instance_head=dict(test_cfg=dict(fill_holes=False)))
