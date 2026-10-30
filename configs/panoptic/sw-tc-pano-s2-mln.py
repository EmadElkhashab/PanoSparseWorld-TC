# S2 with the trajectory MLN (A5, docs/panoptic_plan.md): the tube head whose per-frame query
# embeddings are conditioned on each frame's planned ego transform, on all the data. What S2 is to S1:
# 12 epochs from A5's final checkpoint (--override load_from=work_dirs/a5-traj-mln/epoch_6.pth),
# trunk frozen; compares with S2. On 25% of the data the MLN raised VPQ from 4.9 to 5.6, and the same
# MLN with a constant condition gave nothing (17 Oct), so the gain is the ego plan's.
_base_ = ['./ablations/a5_traj_mln.py']

data = dict(train=dict(load_interval=1))
total_epochs = 12
