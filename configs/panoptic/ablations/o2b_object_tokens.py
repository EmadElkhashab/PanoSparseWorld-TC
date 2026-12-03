# o2 from the all-data detector (o1b) instead of o1.
_base_ = ['./o2_object_tokens.py']

load_from = 'work_dirs/o1b-object-tokens-det-all/epoch_6.pth'
