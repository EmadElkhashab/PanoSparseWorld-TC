# A5 (docs/panoptic_plan.md): trajectory conditioning in the branch. The trunk's MLN, conditioned on
# each frame's planned ego transform (fut2cur), modulates the tube head's per-frame query embeddings
# (traj_mln=True). The variant without it is S1 itself: same setup (trunk frozen, 25%, 6 epochs).
_base_ = ['../sw-tc-pano-s1.py']

model = dict(instance_head=dict(traj_mln=True))
