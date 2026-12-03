# Design 2 probe (2 Nov): the fields with a BEV decoder of their own (decoder='unet'), trained alone on step 0's finished
# model (e2e0's epoch 6: the trunk and the refiner trained jointly, both frozen here). f2 (the two-block body on the
# detached refiner) learned the fields poorly (object PQ 6.4 against f1's 8.5 at 0 s, epoch 3, 300 samples). If the own
# decoder cannot beat r1's tuned rules on these voxels either (first 1000 val samples: r1 6.7, f1 6.0, d2 5.7), design 2
# is done; if it can, the end-to-end version follows. One GPU, one sample per step (the trunk takes one sample per GPU:
# its time embedding fails on two), 25%, 4 epochs: frozen features need fewer.
_base_ = ['./f2_instance_fields_detached.py']

model = dict(freeze_trunk=True, freeze_refiner=True, instance_head=dict(decoder='unet'))
total_epochs = 4
batch_size = 1
load_from = 'work_dirs/e2e0-refiner-joint/epoch_6.pth'
# e2e0 holds S2 + MLN's frozen tube head: keep it out of the fields
revise_keys = [(r'^module\.', ''), (r'^instance_head\.', 'tube_head_unused.')]
