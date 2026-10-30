# A5 control (docs/panoptic_plan.md): the MLN of A5 fed a constant condition instead of the ego plan,
# i.e. a LayerNorm with a learned gain and bias on the per-frame query embeddings. Against A5 it
# tells whether A5's gain comes from the trajectory or from the normalisation.
_base_ = ['./a5_traj_mln.py']

model = dict(instance_head=dict(traj_condition='constant'))
