# g1 (30 Oct): the trunk fine-tuned with its own losses, with pedestrians, motorcycles and barriers added to the classes
# whose true points its Chamfer weights 10x (rare_classes; the released trunk has others, bicycles, construction
# vehicles and cones). The refiner line ended on the forecast's geometry: small objects get no voxels where they are
# (full val, best model: 23% of pedestrians absent at 0 s, 29% near misses), so neither image classes (r5) nor a
# visibility-aware lift can label them. On the released trunk the 10x classes are absent half as often as pedestrians
# and motorcycles (bicycles 15%, cones 12% against 32% and 28%; first 2000 val samples). The instance head and the
# image backbone stay frozen, so only the trunk's own losses train it (the S3 collapse came from the instance
# gradient); 2e-5 as recipe test R1, which drifted the forecast only slightly, with the trunk's own clipping and weight
# decay instead of the decoder's. 25% / 6 epochs from S2 + MLN; go / no-go on the per-class forecast-miss split.
_base_ = ['../sw-tc-pano-s2-mln.py']

model = dict(freeze_trunk=False, freeze_backbone=True, freeze_instance_head=True,
             train_cfg=dict(pts=dict(rare_classes=[0, 1, 2, 5, 6, 7, 8])))
data = dict(train=dict(load_interval=4))
optimizer = dict(lr=2e-5, weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
total_epochs = 6
load_from = 'work_dirs/s2-mln/epoch_12.pth'
