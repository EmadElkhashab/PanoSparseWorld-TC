"""Tube queries that read the refined forecast (design 1, SW-PanoDense; docs/panoptic_plan.md, 31 Oct).

VoxelMaskHead's masks on the refined voxels, but its queries' memory is the refiner's dense BEV features instead of the
trunk's anchors. v1 (VPQ 9.2, no better than the refiner's post-processing) found that queries reading the anchors
cannot separate neighbouring objects: 87% of the points in an anchor touching an object belong to something else. Here
the memory tokens are the refiner's BEV features average-pooled over token_stride x token_stride columns (2,500 per
frame at 4, 1.6 m apart), each placed at its columns' occupancy-weighted height and carrying their occupancy-weighted
class probabilities, in the anchors' layout (one point per token), so TubeQueryHead's decoder (masked cross-attention,
Mask2Former order), matching and losses run unchanged. Trained end to end, the masks' gradients reach the refiner, and
through it the trunk's anchor features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS

from .voxel_mask_head import VoxelMaskHead


@HEADS.register_module()
class DenseTubeHead(VoxelMaskHead):
    def __init__(self, bev_dims=128, token_stride=4, refiner_grad=1.0, **kwargs):
        super().__init__(bev_dims=bev_dims, **kwargs)
        self.token_stride = token_stride
        self.refiner_grad = refiner_grad  # the share of its gradient that reaches the refiner (SparseWorldPanoptic)
        self.token_proj = nn.Sequential(nn.Linear(bev_dims, self.embed_dims), nn.LayerNorm(self.embed_dims))

    def _inputs(self, outs, num_frames):
        """The refiner's BEV tokens in the anchors' layout: features [B, T, A, C], one point per token, normalised
        [B, T, A, 1, 3] and in metres, and class probabilities [B, T, A, 1, S]; A tokens per frame."""
        self._traj = torch.stack([m.float() for m in outs['fut2cur']], 1).flatten(2) \
            if self.traj_mln is not None else None                                      # [B, T, 16]
        if self._traj is not None and self.traj_condition == 'constant':
            self._traj = torch.zeros_like(self._traj)
        r, s = outs['refined'], self.token_stride
        occ = r['occ'].float()                                                           # [N, X, Y, Z]
        N, X, Y, Z = occ.shape
        mass = F.avg_pool2d(occ.sum(-1)[:, None], s).clamp(min=1e-6)                    # [N, 1, X/s, Y/s]
        z = (torch.arange(Z, device=occ.device, dtype=occ.dtype) + 0.5) / Z
        height = F.avg_pool2d((occ * z).sum(-1)[:, None], s) / mass                     # normalised
        sem = F.avg_pool2d((r['cls'].float() * occ[:, None]).sum(-1), s) / mass         # [N, S, X/s, Y/s]
        x, y = sem.shape[-2:]
        ij = torch.stack(torch.meshgrid(torch.arange(x, device=occ.device), torch.arange(y, device=occ.device),
                                        indexing='ij'), -1).to(occ.dtype)
        xy = ((ij + 0.5) / ij.new_tensor([x, y]))[None].expand(N, -1, -1, -1)           # [N, x, y, 2], normalised
        pts_n = torch.cat([xy, height[:, 0, ..., None]], -1).flatten(1, 2)              # [N, A, 3]
        feats = self.token_proj(F.avg_pool2d(r['bev'].float(), s).flatten(2).transpose(1, 2))  # [N, A, C]

        def split(v):  # [T*B, ...] frame-major -> [B, T, ...]
            return v.reshape(num_frames, N // num_frames, *v.shape[1:]).transpose(0, 1)

        lo, hi = self.pc_range[:3], self.pc_range[3:]
        pts_n = split(pts_n)[:, :, :, None]                                              # [B, T, A, 1, 3]
        return split(feats), pts_n, split(sem.flatten(2).transpose(1, 2))[:, :, :, None], pts_n * (hi - lo) + lo
