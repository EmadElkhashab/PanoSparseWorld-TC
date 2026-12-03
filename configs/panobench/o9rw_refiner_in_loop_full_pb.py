# Design 9r at full weight (21 Nov; the supervisor's note 3 of 18 Nov): o9r_refiner_in_loop_pb.py with each of the
# loop's layers 2, 3 and 4 weighing as the last layer (loop_weight 1, so the loop's losses together weigh three times
# the last layer's), as OPUS-V2 sums its per-stage losses with equal weights (their Eq. 7). o9r gave the three
# together the last layer's weight (1/3 each). Inference is design 6's. Everything else is o9r's.
_base_ = ['./o9r_refiner_in_loop_pb.py']

model = dict(voxel_refiner=dict(loop_weight=1.0))
