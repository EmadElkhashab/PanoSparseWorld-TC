# Val-like training test (31 Oct, docs/panoptic_plan.md): as vf0 with the folds swapped, trained on val fold 1 and scored
# on fold 0. A diagnostic only (it trains on val), never a reported model. Its val set is fold 0, so it also scores any
# r1-recipe checkpoint on fold 0.
_base_ = ['./r1_voxel_refiner.py']

data = dict(train=dict(ann_file='work_dirs/valfold/infos_val_fold1.pkl', load_interval=1),
            val=dict(ann_file='work_dirs/valfold/infos_val_fold0.pkl'))
