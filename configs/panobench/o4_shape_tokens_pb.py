# Design 4, shape tokens (10 Nov; docs/panoptic_plan.md, section 0b). On PanoBench an object's voxels are a prototype
# mesh placed in its annotated box: painting the true boxes finds 94% of val's objects at 0 s, the detector's boxes as
# they are 29%, o3's claims of the forecast's voxels 33%, and either of the two 40%. So o3's tokens also decode their
# object's complete shape in the box frame (a shape term in the mask logit) and may take voxels the refiner calls
# free: in training every labelled object voxel and voxels drawn in the matched tokens' boxes join the masks'
# candidates; at test time the voxels in the kept tokens' boxes do (paint). A quality head (Sparse4D v3's centerness)
# scales a token's score, and only tokens of at least paint_thr quality paint. The decode is o3's best rule for VPQ,
# thing claims ranked by mask, with painting; its thresholds are chosen on the dev part of val
# (tools/panoptic/analysis/val_dev.py), never on the scored set. Same start (o1b-pb), data (25%) and schedule
# (6 epochs) as o2b-pb and o3. The gate: VPQ > 10.9 and OccSTQ > 20.9 on PanoBench's set (r1's).
_base_ = ['./o3_object_tokens_assign_pb.py']

model = dict(instance_head=dict(shape=True, quality_weight=1.0,
                                test_cfg=dict(claim='thing', rank='mask', paint=True, paint_thr=0.5, score_thr=0.2)))
