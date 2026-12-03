# Design 3's detector on all the data (docs/panoptic_plan.md, 2 Nov). o1 (25%, 6 epochs) reached mAP 24.4 on the first
# 1000 val samples against the gate's 30. Its centres are unbiased but loose (median error 0.84 m), and it puts a box of
# the right class within 2 m of 42% of the objects step 0's refiner labels stuff, but within 1 m of only 21%. The plan's
# answer to detection's long schedules: pre-train the tokens alone on the frozen trunk with all the data. o1's recipe from
# its epoch 6, 6 more epochs on all the data (four times o1's samples), on GPUs 1 and 2.
_base_ = ['./o1_object_tokens_det.py']

data = dict(train=dict(load_interval=1))
total_epochs = 6
batch_size = 2
load_from = 'work_dirs/o1-object-tokens-det/epoch_6.pth'
revise_keys = [(r'^module\.', '')]
