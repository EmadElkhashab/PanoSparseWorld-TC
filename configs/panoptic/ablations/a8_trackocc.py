# A8 (docs/panoptic_plan.md, 24 Oct): TrackOcc's track queries (Chen et al., ICRA 2025) on the forecast frames, in
# place of the tube queries (TrackOccHead). Frame 0's 200 emerging queries start tracks; a track decodes each later
# frame alone, after a propagation by the ego plan and its own predicted motion, and keeps its object, so the per-frame
# decoding of A1 keeps the tube head's identities. 64 emerging queries per later frame take new objects. A5's setup
# (trajectory MLN, trunk frozen, 25% of the samples, 6 epochs), so it compares directly with A5 (VPQ 5.6).
_base_ = ['./a5_traj_mln.py']

model = dict(instance_head=dict(type='TrackOccHead', num_emerging=64, fp_track_max=20,
                                test_cfg=dict(born_thr=0.5, alive_thr=0.4, dup_iou=0.5, born_needs_segment=True)))
# test_cfg from the full-val sweeps of 25 Oct (docs/panoptic_plan.md): TrackOcc's thresholds (born 0.3, alive 0.25) and
# tracks from every query above them gave VPQ 5.2 with 1.4% ID switches; these give 5.7 with 0.1%
