# Design 2, SW-PanoField (docs/panoptic_plan.md, 31 Oct): step 0's end-to-end model (trunk at S3's rates, the refiner)
# with instance fields on the refiner's BEV features in place of the tube head (models/panoptic/instance_field_head.py):
# centre heatmap, offsets, backward flow and thing classes per column, dense losses that train the refiner too. Its IDs
# and classes go on the refined voxels directly, without the refiner's post-processing. 25%, 6 epochs, against r1
# (VPQ 9.5, OccSTQ 19.9) and step 0.
_base_ = ['./e2e0_refiner_joint.py']

model = dict(
    freeze_instance_head=False,
    instance_head=dict(_delete_=True, type='InstanceFieldHead', bev_dims=128, hidden=128, loss_ramp_iters=2000))
