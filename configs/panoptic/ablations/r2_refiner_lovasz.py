# The voxel refiner with a Lovasz-softmax term (29 Oct, docs/panoptic_plan.md): r1 (25%, 6 epochs, from S2 + MLN) with
# lovasz_weight 1. On the 25% refiner's full-val output, about half of the occupied pedestrian, cone, bicycle and
# motorcycle voxels get another class (mostly manmade or the ground), and 18.3% of the objects at 0 s are covered but
# labelled stuff; Lovasz-softmax weighs each class's IoU equally. Trained on 2 GPUs (1, 2; other users' jobs on GPU 0),
# so its batch is 2 against r1's 3.
_base_ = ['./r1_voxel_refiner.py']

model = dict(voxel_refiner=dict(lovasz_weight=1.0))
