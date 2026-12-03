# Design 3 with a learned voxel assignment (6 Nov; docs/panoptic_plan.md, section 0, step 4). o2b-pb's tokens claim the
# refined voxels by hand rules at test time: a mask probability of 0.5, a score of 0.3 and an existence of 0.5, then
# thing claims ranked by mask, chosen on val (VPQ 11.1 / OccSTQ 20.4 against r1's 10.9 / 20.9). Their masks train
# alone (BCE and dice of the matched tokens), so the unmatched tokens' masks, the competition between tokens and the
# decision to claim a voxel at all never trained. Here a voxel's owner also trains: a softmax over every token's mask and
# no object, against its object's matched token or no object (ObjectTokenHead._assign_loss). At test time each occupied
# voxel goes to its most probable owner (claim 'learned'), with no thresholds. Same start (o1b-pb), data (25%) and
# schedule (6 epochs) as o2b-pb.
_base_ = ['./o2b_object_tokens_pb.py']

model = dict(instance_head=dict(assign_weight=2.0, test_cfg=dict(claim='learned')))
