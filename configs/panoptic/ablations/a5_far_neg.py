# A5 with the far points as negatives in the mask losses (24 Oct, docs/panoptic_plan.md). Every head's bloated
# segments are about three times their object, and 60-65% of the extra voxels are free space in the labels: the
# forecast's own false-positive object voxels. The mask losses never saw those points (only points within 0.6 m of a
# true voxel are sampled), so at inference the masks claim them freely. Here every point is sampled, the far ones as no
# object's (TubeQueryHead far_negatives). Everything else as A5 (VPQ 5.6).
_base_ = ['./a5_traj_mln.py']

model = dict(instance_head=dict(far_negatives=True))
