# Design 9r, the voxel refiner inside SparseWorld-TC's loop (18 Nov; the supervisor's note to train the add-ons within
# the trunk's internal anchor-refinement iterations, and OPUS-V2's point-voxel module supervised after every decoder
# stage; docs/panoptic_plan.md, section 0b). Design 6 (o6) whose voxel refiner also reads the trunk decoder's layers
# 2, 3 and 4 (16, 32 and 64 points per anchor; the last, 128) in training and adds its occupancy and class losses
# there (models/panoptic/voxel_refiner.py, loop_layers), the three together weighing as the last layer's (loop_weight
# 1/3 each), with the gradient into each layer's anchor features as at the last (trunk_grad_inputs 'feat'). Inference
# is design 6's. Everything else is o6's: start (o1b-pb), data (25%), schedule, seed, the one-GPU recipe.
_base_ = ['./o6_object_canvas_pb.py']

model = dict(voxel_refiner=dict(loop_layers=(2, 3, 4), loop_weight=1.0 / 3))
