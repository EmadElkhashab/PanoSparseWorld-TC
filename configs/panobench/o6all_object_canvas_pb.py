# Design 6 (o6, the object canvas) on all the training samples (13 Nov; docs/panoptic_plan.md, section 0b). Prepared,
# not run: an all-data run waits for the user's go-ahead. Everything is o6's (o6_object_canvas_pb.py: same start
# o1b-pb, schedule of 6 epochs, decoding) but the data: every training sample (load_interval 1, 28,130 samples per
# epoch, 4 times the 25% runs'). Two GPUs, one sample each (batch_size 2, as the 25% runs' one GPU with gradients
# accumulated over 2 steps): about 14,000 steps of about 1.6 s per epoch, 6.3 hours, 38 hours in all, then the
# evaluation.
_base_ = ['./o6_object_canvas_pb.py']

data = dict(train=dict(load_interval=1))
total_epochs = 6
batch_size = 2
