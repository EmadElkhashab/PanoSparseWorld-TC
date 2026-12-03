# Design 3's control (o3c: design 3 with the one-GPU recipe, no canvas stage) on all the training samples (16 Nov;
# approved by the user on 16 Nov after design 6's all-data result; docs/panoptic_plan.md, section 0b). The baseline
# that isolates the canvas's gain at full scale: design 6 on all the data (o6all) is this config plus the canvas stage.
# Everything else as o6all_object_canvas_pb.py: every training sample (load_interval 1), 6 epochs, two GPUs with one
# sample each (batch_size 2), start o1b-pb.
_base_ = ['./o3c_design3_control_pb.py']

data = dict(train=dict(load_interval=1))
total_epochs = 6
batch_size = 2
