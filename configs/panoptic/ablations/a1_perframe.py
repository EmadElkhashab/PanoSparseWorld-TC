# A1 / B4 (docs/panoptic_plan.md; integration plan option D, RQ2): per-frame queries with MinVIS
# association in place of tube queries (PerFrameQueryHead). S1's setup (trunk frozen, 25% of the
# samples, 6 epochs), so it compares directly with S1.
_base_ = ['../sw-tc-pano-s1.py']

model = dict(instance_head=dict(type='PerFrameQueryHead'))
