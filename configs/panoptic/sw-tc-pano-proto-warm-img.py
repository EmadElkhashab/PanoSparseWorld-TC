# proto-warm with image features at every point for the point masks (24 Oct, docs/panoptic_plan.md). Every decoding
# of proto-warm (VPQ 4.0 on full val) traded unclaimed objects for bloated ones and never found more: its point masks
# see only the anchor's feature, the point's position and its class, which cannot tell an object's points from its
# neighbours' in the same anchor. Here each point of the last layer is projected into the current frame's six cameras
# and samples FPN level 0 (stride 8), reduced to 32 channels (AnchorPrototypes.sample_images); the point masks embed
# it beside the rest. The points are detached for it. Everything else as proto-warm, so the two differ only in this.
_base_ = ['./sw-tc-pano-proto-warm.py']

model = dict(pts_bbox_head=dict(instance_tokens=dict(point_image=True, image_level=0, image_dims=32)))
