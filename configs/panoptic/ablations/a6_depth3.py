# A6 (docs/panoptic_plan.md): the main model's branch (tube head + trajectory MLN, A5's setup: trunk
# frozen, 25% of the samples, 6 epochs) with 3 decoder layers instead of 200 queries and 6 layers.
_base_ = ['./a5_traj_mln.py']

model = dict(instance_head=dict(num_layers=3))
