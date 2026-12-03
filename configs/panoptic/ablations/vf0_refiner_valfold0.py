# Val-like training test (31 Oct, docs/panoptic_plan.md): r1's refiner recipe trained on val fold 0 (half of the val
# drives, tools/panoptic/analysis/val_folds.py), whose trunk outputs the trunk never saw in training, as at test time,
# and scored on fold 1; against vfc (as many samples from train scenes) and r1 (25% of train) on the same fold. A
# diagnostic only (it trains on val), never a reported model. Its val set is fold 1, so it also scores any r1-recipe
# checkpoint on fold 1.
_base_ = ['./r1_voxel_refiner.py']

data = dict(train=dict(ann_file='work_dirs/valfold/infos_val_fold0.pkl', load_interval=1),
            val=dict(ann_file='work_dirs/valfold/infos_val_fold1.pkl'))
