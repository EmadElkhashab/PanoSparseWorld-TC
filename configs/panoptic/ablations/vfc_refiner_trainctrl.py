# Val-like training test (31 Oct, docs/panoptic_plan.md): the size-matched control for vf0 and vf1, r1's refiner recipe
# trained on 75 random train scenes (3,012 samples, as many as a val fold; tools/panoptic/analysis/val_folds.py), whose
# trunk outputs are as clean as in all of r1's training. Epoch scores on fold 1 as vf0's; scored on both folds after.
_base_ = ['./r1_voxel_refiner.py']

data = dict(train=dict(ann_file='work_dirs/valfold/infos_train_ctrl.pkl', load_interval=1),
            val=dict(ann_file='work_dirs/valfold/infos_val_fold1.pkl'))
