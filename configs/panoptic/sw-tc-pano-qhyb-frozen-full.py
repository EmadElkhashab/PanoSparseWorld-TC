# Hybrid WP5c with the trunk frozen, on all the data: what S2 is to S1. 12 epochs from the 25% run's
# final checkpoint (--override load_from=work_dirs/qhyb-frozen/epoch_6.pth); compares with S2.
_base_ = ['./sw-tc-pano-qhyb-frozen.py']

data = dict(train=dict(load_interval=1))
total_epochs = 12
