"""Tube queries whose masks cover the refined voxels (idea 2, step 2; docs/panoptic_plan.md, 28 Oct).

The voxel refiner (voxel_refiner.py) turns the frozen trunk's points into much better voxels (full val: IoU 69 against
51, VPQ 8.2 against 6.49 on the same head), but the head still assigns its IDs on the trunk's points, and the refiner
can only pass them on to its voxels by neighbourhood: at 0 s 9.4% of the objects stay bloated and 3.9% unclaimed with
the tuned options (first 1000 val samples). Here the tube head's queries, decoder and losses are unchanged (and start
from S2 + MLN's), but the points their masks cover are the refined occupied voxels of each frame, embedded from the
refiner's BEV feature of their column, their position and the refined class and occupancy probabilities. At inference
the refined voxels replace the trunk's before the head runs, and each voxel's mask decides its ID directly: a voxel is
its own point, so the voting has nothing to pool.
"""
import torch
from mmdet.models import HEADS

from .tube_head import TubeQueryHead, mlp, sine_encoding


@HEADS.register_module()
class VoxelMaskHead(TubeQueryHead):
    needs_refined = True  # SparseWorldPanoptic puts the refiner's outputs in outs['refined'] and refines the voxels first

    def __init__(self, bev_dims=128, num_sem_classes=17, **kwargs):
        super().__init__(num_sem_classes=num_sem_classes, **kwargs)
        pe_dims = 3 + 6 * self.num_freqs
        self.voxel_embed = mlp([bev_dims + pe_dims + num_sem_classes + 1, self.embed_dims, self.embed_dims])
        self._refined = self._visible = None

    def loss(self, outs, voxel_semantics, voxel_instances, steps):
        # training covers only camera-visible voxels: the refiner, supervised there only, calls about two thirds of the
        # grid occupied (420k voxels per frame), mostly where nothing is scored
        self._refined, self._visible = outs['refined'], outs.get('mask_camera')
        try:
            return super().loss(outs, voxel_semantics, voxel_instances, steps)
        finally:
            self._visible = None

    def predict(self, outs, results, steps, **kwargs):
        self._refined, self._visible = outs['refined'], None
        return super().predict(outs, results, steps, **kwargs)

    @staticmethod
    def _mask_logits(m, emb, centre, scale, xyz, chunk=65536):
        """TubeQueryHead's mask logits [M, n], in chunks of points: at inference a frame has about 310k voxels, and the
        Gaussian term's [M, n, 3] intermediates alone took about 1 GB."""
        return torch.cat([TubeQueryHead._mask_logits(m, emb[i:i + chunk], centre, scale, xyz[i:i + chunk])
                          for i in range(0, max(len(xyz), 1), chunk)], dim=1)

    def _voxels(self, n):
        """Indices [V, 3] and centres [V, 3] (metres) of the refined occupied voxels of frame-major item n."""
        occupied = self._refined['occupied'][n]
        if self._visible is not None:
            occupied = occupied & self._visible[n].bool()
        idx = occupied.nonzero()
        lo = self.pc_range[:3]
        return idx, lo + (idx.float() + 0.5) * self.voxel_size

    def _voxel_embed(self, n, idx, centres):
        """Embeddings [V, C] of voxels: the refiner's BEV feature of the column, the position, the refined class and
        occupancy probabilities."""
        r = self._refined
        x, y, z = idx.unbind(-1)
        lo, hi = self.pc_range[:3], self.pc_range[3:]
        feats = torch.cat([r['bev'][n][:, x, y].T.float(), sine_encoding((centres - lo) / (hi - lo), self.num_freqs),
                           r['cls'][n][:, x, y, z].T.float(), r['occ'][n][x, y, z][:, None].float()], -1)
        return self.voxel_embed(feats)

    def _frame_points(self, feats, pts_n, sem_p, pts_m, b, t):
        n = t * feats.shape[0] + b
        idx, centres = self._voxels(n)
        return centres, lambda i: self._voxel_embed(n, idx[i], centres[i])

    def _predict_points(self, feats, pts_n, sem_p, pts_m, results, t, ctr_dist_thr, sem_score_thr, chunk=65536):
        idx, centres = self._voxels(t)                                                     # B = 1: item t
        x, y, z = idx.unbind(-1)
        sem_cls = self._refined['cls'][t][:, x, y, z].argmax(0)
        # in chunks: about 310k occupied voxels per frame at inference (all of the grid, not only the visible part)
        emb = torch.cat([self._voxel_embed(t, idx[i:i + chunk], centres[i:i + chunk])
                         for i in range(0, max(len(idx), 1), chunk)])
        return centres, emb, torch.ones_like(sem_cls, dtype=torch.bool), sem_cls
