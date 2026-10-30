# A9 (docs/panoptic_plan.md, 27 Oct): object anchors that own their points. 200 object anchors run through their own
# copy of the trunk's decoder (released weights, tools/panoptic/convert_obj_decoder.py); each is one object's tube,
# Hungarian-matched over the frames, and its points in every frame are its object's voxels (ObjectPointHead). The
# trunk stays frozen, so the scene forecast is the released one; the object decoder trains end to end from the image
# features. S1's setup otherwise (25% of the samples, 6 epochs), so it compares with A5 (VPQ 5.6) and S1 (4.9).
_base_ = ['../sw-tc-pano-s1.py']

model = dict(
    instance_head=dict(
        _delete_=True,
        type='ObjectPointHead',
        num_queries=200,
        num_classes=10,
        embed_dims=256,
        pc_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4],
        max_target_dist=0.6,
        test_cfg=dict(score_thr=0.5, point_thr=0.5, overlap_thr=0.5)))
load_from = 'work_dirs/init/sw-tc-small-objdec.pth'
