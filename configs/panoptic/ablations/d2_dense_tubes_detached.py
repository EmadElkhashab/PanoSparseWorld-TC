# Design 1 again (1 Nov), with the refiner kept to its own losses. In d1 the head's mask losses reached the refiner in
# full and crowded them out: its occupancy loss stayed at 0.21-0.24 (step 0: 0.09-0.11), and on 300 samples it scored
# VPQ 0.3 and 2.0 with IoU 51.0 and 57.0 after epochs 1 and 2 (step 0: 65-66), so d1 was stopped in epoch 3. Here the
# head reads the refiner's outputs detached, so the refiner trains as in step 0 and the head learns on its features.
_base_ = ['./d1_dense_tubes.py']

model = dict(instance_head=dict(refiner_grad=0.0))
