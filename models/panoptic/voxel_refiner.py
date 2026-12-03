"""A learned voxel decoder for the forecast (idea 2, step 1; docs/panoptic_plan.md, 27 Oct).

The trunk turns its points into voxels by thresholding each point's class scores (and padding), so an object whose
surface the points miss by a voxel is lost: 27.1% of the objects at 0 s lie within one voxel of the forecast's
occupancy but are not covered by it, and no instance head can find them. This module reads the frozen trunk's final
points of every frame (mean class probabilities, log point count and projected anchor features per voxel, the 16
heights folded into channels as in FlashOcc), refines them with a small 2D U-Net over the 200 x 200 BEV grid, and
predicts per voxel an occupancy logit and 17 class logits. Losses on the camera-visible voxels: BCE on occupancy and
a class-weighted cross-entropy on the occupied ones, optionally with a Lovasz-softmax term (lovasz_weight, 29 Oct).
With image_dims (29 Oct) it also reads the current frame's images at every voxel (_image_volume), since the trunk's
anchor features are shared by all points of an anchor and cannot tell a pedestrian from the wall beside it. With
image_head (29 Oct) a small 2D head reads them first and predicts each image cell's class, trained on the labels
rendered into the views (RenderOccLabels2D) with image_seg_weight; its class probabilities are sampled too. With
depth_bins (31 Oct) the head also predicts how far the first surface on each cell's ray is (trained on the rendered
labels' depths with image_depth_weight), and every voxel reads, from the views that see it, the probability that the
surface lies at its depth, in front of it or beyond it (then the voxel is visible free space), and the class
probabilities weighted by the first, so the image's evidence sits on one voxel of the ray instead of all of them.
With trunk_grad_inputs (31 Oct, the end-to-end designs) its losses reach the trunk through what it reads: 'feat' the
anchor features, 'sem' the class scores (default: neither, the trunk detached as before).

With loop_layers (18 Nov, design 9r; the supervisor's note to train the add-ons inside SparseWorld-TC's loop, and
OPUS-V2's point-voxel module supervised after every decoder stage) the refiner also reads the points, class scores and
anchor features of those earlier layers of the trunk's decoder (layer 2 has 16 points per anchor, 3 has 32, 4 has 64;
the last, 5, 128) and adds its losses there, with its own weights and loop_weight per layer (loop_loss); the gradient
reaches each layer's anchor features as trunk_grad_inputs lets it at the last. Inference reads the last layer only.

At inference it post-processes the panoptic output of any instance head (refine): voxels it calls free are dropped
(also those the head gave an ID: the head's bloat), voxels it calls occupied are added with its class, and an added
object voxel takes a neighbouring ID with that ID's class (as the heads' hole filling does). The head's IDs and classes
stay on the voxels both keep; the other kept voxels take the refined class. sem_pred_trunk keeps the trunk's own
classes at the same voxels, so the trunk's forecast can still be scored.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import HEADS

from .tube_head import grad_scale

FREE = 17


class ResBlock(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dims, dims, 3, padding=1, bias=False), nn.GroupNorm(8, dims),
                                  nn.ReLU(inplace=True), nn.Conv2d(dims, dims, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, dims))

    def forward(self, x):
        return F.relu(x + self.body(x))


def lovasz_softmax(probs, labels):
    """Lovasz-softmax loss (Berman et al., CVPR 2018) of probabilities [P, C] against labels [P], averaged over the
    classes present in labels: a surrogate of 1 - IoU per class, so a small class counts as much as a large one."""
    losses = []
    for c in labels.unique():
        fg = (labels == c).float()
        errors, order = (fg - probs[:, c]).abs().sort(descending=True)
        fg = fg[order]
        gts = fg.sum()
        jaccard = 1 - (gts - fg.cumsum(0)) / (gts + (1 - fg).cumsum(0))
        jaccard[1:] = jaccard[1:] - jaccard[:-1]          # the Lovasz extension's gradient
        losses.append(errors @ jaccard)
    return torch.stack(losses).mean()


def conv_gn(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False), nn.GroupNorm(8, cout),
                         nn.ReLU(inplace=True))


@HEADS.register_module()
class VoxelRefiner(BaseModule):
    def __init__(self, num_classes=17, embed_dims=256, feat_dims=8, hidden=128, grid=(200, 200, 16),
                 class_weights=None, occ_weight=1.0, cls_weight=1.0, num_things=10, test_cfg=None, init_cfg=None,
                 lovasz_weight=0.0, image_dims=0, image_level=0, image_in_dims=256, num_views=6, image_frames=1,
                 pc_range=(-40.0, -40.0, -1.0, 40.0, 40.0, 5.4), image_head=0, image_seg_weight=0.0, depth_bins=0,
                 depth_range=(1.0, 57.0), image_depth_weight=0.0, trunk_grad_inputs=(), loop_layers=(), loop_weight=1.0,
                 loop_checkpoint=True):
        super().__init__(init_cfg)
        # design 9r (18 Nov); loop_checkpoint recomputes the earlier layers' passes in the backward pass instead of
        # keeping their activations (about 1.5 GB each), so a training keeps room for its epoch scores beside it
        self.loop_layers, self.loop_weight, self.loop_checkpoint = tuple(loop_layers), float(loop_weight), loop_checkpoint
        self.num_classes, self.grid, self.num_things = num_classes, tuple(grid), num_things
        self.trunk_grad_inputs = tuple(trunk_grad_inputs)
        self.occ_weight, self.cls_weight = occ_weight, cls_weight
        # image_dims (29 Oct): with perfect classes on the forecast's object voxels, a head that only groups them could
        # reach VPQ 31.8 instead of 14.4 (full val, 25% refiner, baselines.py ub --relabel --shell 1.8 --fp-segments)
        self.image_dims, self.image_level, self.num_views = image_dims, image_level, num_views
        self.pc_range = tuple(float(v) for v in pc_range)  # not a buffer: mmcv saves non-persistent ones too
        # image_frames (29 Oct): with perfect grouping, the 1-voxel shell of false-positive object voxels around true
        # objects costs 11 VPQ (30.6 to 19.6, ub --shell 1.8), and the refiner's confidence cannot pick it out
        # (id_occ_thr); one view cannot either, since a voxel in front of a surface projects onto the surface
        self.image_frames = image_frames
        # image_head (29 Oct): with the head's IDs, true classes on the object voxels the refiner calls stuff and
        # components on the object voxels left without an ID would give VPQ 14.4 instead of 9.5 (25% refiner, full val),
        # +1.5 per quarter of the objects fixed; r3 read the frozen features through a 1x1 projection, without spatial
        # context in the image, and learned only through the 3D loss, where one pixel serves every voxel on its ray
        self.image_head, self.image_seg_weight = image_head, image_seg_weight
        # depth_bins (31 Oct): the segments the head finds would reach VPQ 23.95 instead of 10.15 with only their true
        # object's voxels (full val, best model); the extra voxels are mostly free in the labels and lie mostly on the
        # side toward the ego, and neither the refiner's confidence nor the prediction's own shape picks them out
        # (learned voxel trimming: AUC 0.69). A view's features alone cannot either: they serve every voxel on the ray
        # (depth_range: metres along the camera axis, depth_bins uniform bins and one more for no surface in range)
        assert not depth_bins or image_head, 'the depth head reads the image head\'s features'
        self.depth_bins, self.depth_range, self.image_depth_weight = depth_bins, tuple(depth_range), image_depth_weight
        # lovasz_weight (29 Oct): small objects lose most to stuff classes (full val, 25% refiner: about half of the
        # occupied pedestrian, cone, bicycle and motorcycle voxels get another class, mostly manmade or the ground)
        self.lovasz_weight = lovasz_weight
        # fill_iters (28 Oct): the IDs grow this many voxels into refined object voxels without one (added voxels, and
        # with fill_kept also the kept ones): at 1, 9.1% of the objects at 0 s were covered by the refined forecast but
        # left without an ID (full val, VPQ 8.2)
        # trim_stuff (28 Oct): a voxel the head gave an ID loses it where the refined class is not an object class (the
        # head's bloat onto road or buildings); the refined semantics beat the trunk's (full val mIoU 35.7 against 31.2)
        # fill_same_class (28 Oct): an ID grows only into voxels of its own class, so a pedestrian beside a car does not
        # join the car (with the tuned growth, 9.6% of the objects at 0 s are bloated on full val, VPQ 9.1)
        # id_occ_thr (29 Oct): a voxel keeps its ID only where the refined occupancy probability reaches it; the voxel
        # stays occupied with its class. Bloated objects' IDs are 2.5 times their size, the rest mostly free in the
        # labels (the objects' shells), and object voxels without an ID cost nothing in PQ
        # thing_bias (29 Oct): added to the object classes' logits before the argmax, so a voxel the refiner finds
        # nearly as likely an object as stuff becomes one (18% of the objects at 0 s are covered but labelled stuff)
        self.test_cfg = dict(occ_thr=0.5, fill_iters=1, fill_kept=False, trim_stuff=False, fill_same_class=False,
                             id_occ_thr=0.0, thing_bias=0.0)
        self.test_cfg.update(test_cfg or {})
        Z = self.grid[2]
        self.feat_proj = nn.Linear(embed_dims, feat_dims)
        if image_head:
            self.image_net = nn.Sequential(conv_gn(image_in_dims, image_head), conv_gn(image_head, image_head))
            self.image_seg = nn.Conv2d(image_head, num_classes, 1)
        if depth_bins:
            self.image_depth = nn.Conv2d(image_head, depth_bins + 1, 1)
        if image_dims:
            self.image_proj = nn.Conv2d(image_head or image_in_dims, image_dims, 1)
        D = image_dims + (num_classes if image_head else 0)                  # sampled channels per voxel and height
        D_all = D + (D + 1 if image_frames > 1 else 0) + (3 + num_classes if depth_bins else 0)
        image_channels = D_all * Z + 1 if image_dims else 0
        self.stem = conv_gn((num_classes + 1 + feat_dims) * Z + image_channels, hidden, k=1)
        self.enc1 = nn.Sequential(ResBlock(hidden), ResBlock(hidden))
        self.down = conv_gn(hidden, 2 * hidden, stride=2)
        self.enc2 = nn.Sequential(ResBlock(2 * hidden), ResBlock(2 * hidden))
        self.up = nn.ConvTranspose2d(2 * hidden, hidden, 2, stride=2)
        self.dec = nn.Sequential(conv_gn(2 * hidden, hidden), ResBlock(hidden))
        self.head = nn.Conv2d(hidden, (1 + num_classes) * Z, 1)
        weights = torch.ones(num_classes) if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float)
        self.register_buffer('class_weights', weights)

    # ------------------------------------------------------------------ the network
    def _volume(self, outs):
        """Per voxel of every frame: mean class probabilities, log point count and mean projected anchor feature of
        the trunk's final points in it, heights folded into channels: [N, (S + 1 + F) * Z, X, Y], N = T * B."""
        def trunk(x, name):  # detached unless trunk_grad_inputs lets the gradient through
            return grad_scale(x.float(), 1.0 if name in self.trunk_grad_inputs else 0.0)

        pts = outs['all_refine_pts'][-1].detach().float().clamp(0, 1)                    # [N, A, P, 3]
        probs = trunk(outs['all_cls_scores'][-1], 'sem').sigmoid()                       # [N, A, P, S]
        feats = self.feat_proj(trunk(outs['query_feat'], 'feat'))                        # [N, A, F]
        N, A, P, _ = pts.shape
        X, Y, Z = self.grid
        size = pts.new_tensor(self.grid)
        idx = torch.minimum((pts * size).floor(), size - 1).long()
        lin = (idx[..., 0] * Y + idx[..., 1]) * Z + idx[..., 2] + torch.arange(N, device=pts.device)[:, None, None] * (X * Y * Z)
        vals = torch.cat([probs, probs.new_ones(N, A, P, 1), feats[:, :, None].expand(-1, -1, P, -1)], -1)
        vol = vals.new_zeros(N * X * Y * Z, vals.shape[-1]).index_add_(0, lin.flatten(), vals.flatten(0, 2))
        S = probs.shape[-1]
        count = vol[:, S:S + 1]
        vol = torch.cat([vol[:, :S] / count.clamp(min=1), torch.log1p(count), vol[:, S + 1:] / count.clamp(min=1)], -1)
        return vol.view(N, X, Y, Z, -1).permute(0, 4, 3, 1, 2).reshape(N, -1, X, Y)

    def _image_volume(self, outs):
        """Per voxel of every frame: the current frame's image features at its centre, from FPN level image_level
        reduced to image_dims channels (_image_maps: with image_head also the 2D head's class probabilities, D channels
        in all) and averaged over the cameras that see it (0 where none does), heights folded
        into channels as in _volume, plus the frame's time (0 to 1) as one channel, since only at 0 s do the objects
        stand where the images show them: [N, D * Z + 1, X, Y]. Each centre is moved into the current ego frame
        (fut2cur) and projected into the first num_views views, as SparseWorldSampling projects its sampling points.
        With image_frames > 1 also, per channel, the spread (standard deviation) of these features over the views of
        the last image_frames frames that see the voxel, and the share of those views that see it, without gradients
        (8 times the samples): the earlier frames' views project from the current ego frame too (compose_lidar2img),
        so a static surface looks alike from every earlier camera position, the free space in front of it does not.
        Then [N, (2 D + 1) * Z + 1, X, Y]. With depth_bins also the depth evidence (_depth_evidence), 3 + S channels
        per height more."""
        img_metas, fut2cur, N, H = outs['img_metas'], outs['fut2cur'], self.num_views, self.image_frames
        feat = outs['neck_feats'][self.image_level][:, :N * H].float()                   # [B, H * N, C, h, w]
        B = feat.shape[0]
        f, _, dlog = self._image_maps(feat.flatten(0, 1), with_depth=True)
        f = f.view(B, N * H, -1, *f.shape[-2:])
        if self.depth_bins:   # the in-range bins' probabilities and their running sum, a volume over the bins
            p = dlog.softmax(1)[:, :self.depth_bins]
            dvol = torch.stack([p, p.cumsum(1)], 1).view(B, N * H, 2, self.depth_bins, *p.shape[-2:])
        lidar2img = f.new_tensor(np.asarray([m['lidar2img'] for m in img_metas], dtype=np.float32))[:, :N * H]
        ego2lidar = f.new_tensor(np.asarray([m['ego2lidar'] for m in img_metas], dtype=np.float32))
        occ2img = lidar2img @ ego2lidar[:, None]                                          # [B, H * N, 4, 4]
        X, Y, Z = self.grid
        lo, hi = f.new_tensor(self.pc_range[:3]), f.new_tensor(self.pc_range[3:])
        idx = torch.stack(torch.meshgrid(*[torch.arange(n, device=f.device) for n in self.grid], indexing='ij'), -1)
        centres = (idx.view(-1, 3) + 0.5) * (hi - lo) / lo.new_tensor(self.grid) + lo     # [X*Y*Z, 3], metres
        centres = torch.cat([centres, torch.ones_like(centres[:, :1])], -1)
        img_h, img_w = img_metas[0]['img_shape'][0][:2]
        T, vols = len(fut2cur), []
        for t in range(T):                                                                 # frame-major, as the trunk
            for b in range(B):
                pts = centres @ fut2cur[t][b].to(f).T                                      # the current ego frame
                total, _, seen = self._sample(f[b, :N], occ2img[b, :N], pts, img_w, img_h)
                parts = [total / seen.clamp(min=1)]                                        # [D, X*Y*Z]
                if self.depth_bins:
                    parts += self._depth_evidence(f[b, :N, :self.num_classes], dvol[b, :N], occ2img[b, :N], pts,
                                                  img_w, img_h)
                if H > 1:
                    with torch.no_grad():
                        s1 = s2 = n = 0
                        ref = parts[0].detach()                    # centred: E[x^2] - E[x]^2 cancels in float32
                        for h in range(H):
                            v = slice(h * N, (h + 1) * N)
                            a, q, k = self._sample(f[b, v], occ2img[b, v], pts, img_w, img_h, ref)
                            s1, s2, n = s1 + a, s2 + q, n + k
                        mean = s1 / n.clamp(min=1)
                        parts += [(s2 / n.clamp(min=1) - mean * mean).clamp(min=0).sqrt(), (n / (H * N))[None]]
                vol = torch.cat(parts).view(-1, X, Y, Z).permute(0, 3, 1, 2).reshape(-1, X, Y)
                vols.append(torch.cat([vol, vol.new_full((1, X, Y), t / max(T - 1, 1))]))
        return torch.stack(vols)

    def _image_maps(self, feat, with_depth=False):
        """What _image_volume samples from views' features feat [V, C, h, w]: [V, D, h, w], and the 2D head's class
        logits [V, S, h, w] (None without image_head); with_depth also its depth logits [V, depth_bins + 1, h, w] (None
        without depth_bins)."""
        if not self.image_head:
            maps = self.image_proj(feat), None
            return maps + (None,) if with_depth else maps
        x = self.image_net(feat)
        seg = self.image_seg(x)
        maps = torch.cat([seg.softmax(1), self.image_proj(x)], 1), seg
        if not with_depth:
            return maps
        return maps + (self.image_depth(x) if self.depth_bins else None,)

    def _depth_evidence(self, seg, dvol, occ2img, pts, img_w, img_h):
        """From the views that see each point pts [P, 4] (homogeneous, the current ego frame), projected by occ2img
        [V, 4, 4]: the depth head's probability that the first surface on the point's ray lies at the point's depth (its
        bin), beyond it (the point is visible free space) and in front of it (the point is hidden), [3, P], and the 2D
        head's class probabilities seg [V, S, h, w] at the point weighted by the first, [S, P], each averaged over those
        views. dvol [V, 2, depth_bins, h, w]: the in-range bins' probabilities and their running sum."""
        cam = torch.einsum('vij,nj->vni', occ2img, pts)                                    # [V, P, 4]
        depth = cam[..., 2]
        uv = cam[..., :2] / depth.clamp(min=1e-5)[..., None] / cam.new_tensor([float(img_w), float(img_h)])
        seen = ((depth > 1e-5) & (uv > 0).all(-1) & (uv < 1).all(-1)).float()             # [V, P]
        lo, hi = self.depth_range
        grid = torch.cat([uv * 2 - 1, ((depth - lo) / (hi - lo) * 2 - 1)[..., None]], -1)  # u, v, then the bins' axis
        s = F.grid_sample(dvol, grid[:, :, None, None], align_corners=False, padding_mode='border')[..., 0, 0]
        surf, upto = s[:, 0], s[:, 1]                                                       # [V, P]
        ev = torch.stack([surf, 1 - upto, upto - surf], 1) * seen[:, None]                 # at, beyond, in front
        cls = F.grid_sample(seg, (uv * 2 - 1)[:, :, None], align_corners=False)[..., 0] * (surf * seen)[:, None]
        n = seen.sum(0).clamp(min=1)
        return [ev.sum(0) / n, cls.sum(0) / n]

    def _depth_target(self, depth):
        """The depth bins of rendered depths [..., h, w] (metres): depth_bins (no surface in range) where no voxel was
        rendered (0), -100 (ignored) outside depth_range."""
        lo, hi = self.depth_range
        b = ((depth - lo) / (hi - lo) * self.depth_bins).floor().long()
        b = torch.where((depth >= lo) & (depth < hi), b, torch.full_like(b, -100))
        return torch.where(depth <= 0, torch.full_like(b, self.depth_bins), b)

    def _classes(self, logits):
        """The refined class [N, X, Y, Z] from class logits (or log-probabilities) [N, S, X, Y, Z], with thing_bias added
        to the object classes (1 to num_things)."""
        bias = self.test_cfg['thing_bias']
        if bias:
            logits = logits.clone()
            logits[:, 1:self.num_things + 1] += bias
        return logits.argmax(1)

    @staticmethod
    def _sample(f, occ2img, pts, img_w, img_h, ref=None):
        """Features f [V, D, h, w] of V views at the points pts [P, 4] (homogeneous, the current ego frame) projected by
        occ2img [V, 4, 4]: their sum over the views that see each point [D, P] (with ref [D, P]: the sum of their
        differences from it, and the sum of the squared differences) and the number of those views [P]."""
        cam = torch.einsum('vij,nj->vni', occ2img, pts)                                    # [V, P, 4]
        depth = cam[..., 2]
        uv = cam[..., :2] / depth.clamp(min=1e-5)[..., None] / cam.new_tensor([float(img_w), float(img_h)])
        seen = ((depth > 1e-5) & (uv > 0).all(-1) & (uv < 1).all(-1)).float()             # [V, P]
        s = F.grid_sample(f, (uv * 2 - 1)[:, :, None], align_corners=False)[..., 0]       # [V, D, P]
        s = (s if ref is None else s - ref[None]) * seen[:, None]
        return s.sum(0), (s * s).sum(0) if ref is not None else None, seen.sum(0)

    def features(self, outs):
        """The decoder's BEV features [N, H, X, Y], occupancy logits [N, X, Y, Z] and class logits [N, S, X, Y, Z]."""
        vol = self._volume(outs)
        if self.image_dims:
            vol = torch.cat([vol, self._image_volume(outs)], 1)
        x = self.enc1(self.stem(vol))
        y = self.up(self.enc2(self.down(x)))
        bev = self.dec(torch.cat([x, y[..., :x.shape[-2], :x.shape[-1]]], 1))
        out = self.head(bev)                                                                  # [N, (1 + S) * Z, X, Y]
        N, _, X, Y = out.shape
        out = out.view(N, 1 + self.num_classes, self.grid[2], X, Y).permute(0, 1, 3, 4, 2)  # [N, 1 + S, X, Y, Z]
        return bev, out[:, 0], out[:, 1:]

    def forward(self, outs):
        """Occupancy logits [N, X, Y, Z] and class logits [N, S, X, Y, Z]."""
        return self.features(outs)[1:]

    @torch.no_grad()
    def refined(self, outs):
        """What a head on the refined voxels reads (VoxelMaskHead): BEV features, occupancy and class probabilities,
        and the occupied voxels (occ_thr), all frame-major [N, ...]."""
        return self.as_refined(*self.features(outs))

    def as_refined(self, bev, occ_logit, cls_logit, grad=1.0):
        """refined's dict from features' outputs, with their gradients (a head that trains the refiner too), scaled by
        grad (0 detaches: the head's masks crowded out the refiner's own losses in d1, 1 Nov)."""
        bev, occ_logit, cls_logit = (grad_scale(x, grad) for x in (bev, occ_logit, cls_logit))
        occ = occ_logit.sigmoid()
        return dict(bev=bev, occ=occ, cls=cls_logit.softmax(1), occupied=(occ > self.test_cfg['occ_thr']).detach())

    @torch.no_grad()
    def refine_occupancy(self, results, refined):
        """The refined occupancy and classes in place of the trunk's, before a head assigns IDs on them (one sample,
        one dict per frame); the trunk's voxels the refiner drops stay listed as free, so sem_pred_trunk still scores."""
        classes = self._classes(refined['cls'].clamp(min=1e-12).log())
        for t, r in enumerate(results):
            r.update(refine_frame({k: v for k, v in r.items() if k != 'inst_pred'}, refined['occupied'][t], classes[t],
                                  self.num_things, fill_iters=0))
        return results

    # ------------------------------------------------------------------ training
    def loss(self, outs, voxel_semantics, mask_camera=None, gt_seg_2d=None, gt_depth_2d=None, logits=None):
        """BCE on occupancy and class-weighted CE on the occupied voxels (with lovasz_weight also Lovasz-softmax), all on
        the camera-visible voxels. voxel_semantics / mask_camera: [N, X, Y, Z], frame-major as the trunk's outputs.
        With image_seg_weight also the 2D head's class-weighted CE against gt_seg_2d [B, num_views, h, w], the labels
        rendered into the current views (255: no voxel seen); with image_depth_weight its depth head's CE against the
        bins of gt_depth_2d [B, num_views, h, w], those voxels' depths (_depth_target). logits: features' occupancy and
        class logits when they are already computed (one pass for these losses and a head that reads them)."""
        occ_logit, cls_logit = self(outs) if logits is None else logits
        sem = voxel_semantics.long()
        valid = mask_camera.bool() if mask_camera is not None else torch.ones_like(sem, dtype=torch.bool)
        occupied = sem != FREE
        l_occ = F.binary_cross_entropy_with_logits(occ_logit[valid], occupied[valid].float())
        sel = valid & occupied
        if sel.any():
            logits = cls_logit.permute(0, 2, 3, 4, 1)[sel]
            l_cls = F.cross_entropy(logits, sem[sel], weight=self.class_weights)
        else:
            l_cls = cls_logit.sum() * 0
        losses = dict(loss_refine_occ=self.occ_weight * l_occ, loss_refine_cls=self.cls_weight * l_cls)
        if self.lovasz_weight:
            l_lov = lovasz_softmax(logits.float().softmax(-1), sem[sel]) if sel.any() else cls_logit.sum() * 0
            losses['loss_refine_lovasz'] = self.lovasz_weight * l_lov
        with_seg = bool(self.image_seg_weight) and gt_seg_2d is not None
        with_depth = bool(self.image_depth_weight) and gt_depth_2d is not None
        if with_seg or with_depth:
            feat = outs['neck_feats'][self.image_level][:, :self.num_views].float().flatten(0, 1)
            _, seg, dlog = self._image_maps(feat, with_depth=True)
        if with_depth:
            target = self._depth_target(gt_depth_2d.flatten(0, 1).float())
            if dlog.shape[-2:] != target.shape[-2:]:
                dlog = F.interpolate(dlog, size=target.shape[-2:], mode='bilinear', align_corners=False)
            losses['loss_refine_depth'] = self.image_depth_weight * F.cross_entropy(dlog, target, ignore_index=-100)
        if with_seg:
            target = gt_seg_2d.flatten(0, 1).long()
            if seg.shape[-2:] != target.shape[-2:]:
                seg = F.interpolate(seg, size=target.shape[-2:], mode='bilinear', align_corners=False)
            if (target != 255).any():
                l_seg = F.cross_entropy(seg, target, weight=self.class_weights, ignore_index=255)
            else:
                l_seg = seg.sum() * 0
            losses['loss_refine_seg'] = self.image_seg_weight * l_seg
        return losses

    # ------------------------------------------------------------------ inference
    @staticmethod
    def layer_view(outs, layer):
        """outs as the refiner reads them, with the trunk decoder's layer `layer` in place of its last: that layer's
        points, class scores and anchor features (all_query_feats)."""
        view = dict(outs)
        view.update(all_refine_pts=[outs['all_refine_pts'][layer]], all_cls_scores=[outs['all_cls_scores'][layer]],
                    query_feat=outs['all_query_feats'][layer])
        return view

    def loop_loss(self, outs, voxel_semantics, mask_camera=None):
        """Design 9r: the refiner's occupancy and class losses on each of loop_layers, scaled by loop_weight, named
        'loop<layer>.<name>' (mmdet sums every key holding 'loss')."""
        losses = {}
        for layer in self.loop_layers:
            view = self.layer_view(outs, layer)
            if self.loop_checkpoint and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                def logits_of(pts, cls, feat, view=view):
                    return self(dict(view, all_refine_pts=[pts], all_cls_scores=[cls], query_feat=feat))
                logits = checkpoint(logits_of, view['all_refine_pts'][0], view['all_cls_scores'][0],
                                    view['query_feat'], use_reentrant=False)
            else:
                logits = self(view)
            part = self.loss(view, voxel_semantics, mask_camera, logits=logits)
            losses.update({f'loop{layer}.{k}': self.loop_weight * v for k, v in part.items()})
        return losses

    @torch.no_grad()
    def refine(self, outs, results):
        """Post-process the panoptic results of one sample (one dict per frame), as described above."""
        occ_logit, cls_logit = self(outs)
        occ = occ_logit.sigmoid()
        occupied = occ > self.test_cfg['occ_thr']                                         # [T, X, Y, Z]
        classes = self._classes(cls_logit)
        id_thr = self.test_cfg['id_occ_thr']
        for t, r in enumerate(results):
            r.update(refine_frame(r, occupied[t], classes[t], self.num_things, self.test_cfg['fill_iters'],
                                  self.test_cfg['fill_kept'], self.test_cfg['trim_stuff'],
                                  self.test_cfg['fill_same_class'], occ[t] < id_thr if id_thr > 0 else None))
        return results


def _neighbour_id(inst):
    """The largest ID in each voxel's 3 x 3 x 3 neighbourhood (0: none)."""
    return F.max_pool3d(inst[None, None].float(), 3, stride=1, padding=1)[0, 0].long()


def refine_frame(result, occupied, classes, num_things=10, fill_iters=1, fill_kept=False, trim_stuff=False,
                 fill_same_class=False, no_id=None):
    """One frame's refined sparse result (occ_loc, sem_pred, inst_pred, sem_pred_trunk) from the head's result and the
    refined occupancy [X, Y, Z] (bool) and classes [X, Y, Z] (torch, on any device). Object voxels without an ID take a
    neighbouring one, repeated fill_iters times: added voxels, and with fill_kept also kept ones; with fill_same_class
    only an ID of the voxel's own refined class. With trim_stuff an ID voxel whose refined class is not an object class
    loses the ID and takes the refined class. Voxels in no_id [X, Y, Z] (bool) end without an ID, keeping their class."""
    dev = occupied.device
    loc = torch.as_tensor(np.asarray(result['occ_loc']).reshape(-1, 3).astype(np.int64), device=dev)
    idx = tuple(loc.T)
    sem = torch.full(occupied.shape, FREE, dtype=torch.long, device=dev)
    inst = torch.zeros(occupied.shape, dtype=torch.long, device=dev)
    trunk = torch.full(occupied.shape, FREE, dtype=torch.long, device=dev)
    sem[idx] = torch.as_tensor(np.asarray(result['sem_pred']).astype(np.int64), device=dev)
    if result.get('inst_pred') is not None:
        inst[idx] = torch.as_tensor(np.asarray(result['inst_pred']).astype(np.int64), device=dev)
    trunk[idx] = torch.as_tensor(np.asarray(result.get('sem_pred_trunk', result['sem_pred'])).astype(np.int64), device=dev)

    new_inst = torch.where(occupied, inst, torch.zeros_like(inst))
    new_sem = torch.where(occupied, torch.where(new_inst > 0, sem, classes), torch.full_like(sem, FREE))
    if trim_stuff:
        cut = (new_inst > 0) & ((classes < 1) | (classes > num_things))
        new_inst[cut], new_sem[cut] = 0, classes[cut]
    # an object voxel without an ID takes a neighbouring ID, with that ID's class
    thing = (new_sem >= 1) & (new_sem <= num_things)
    open_ = occupied & thing & (new_inst == 0) & ((sem == FREE) | fill_kept)
    if open_.any() and new_inst.any():
        cls_of_id = torch.zeros(int(new_inst.max()) + 1, dtype=torch.long, device=dev)
        cls_of_id[new_inst[new_inst > 0]] = new_sem[new_inst > 0]
        for _ in range(fill_iters):
            if fill_same_class:  # an open voxel's class is the refined one (new_sem = classes where there is no ID)
                pooled = torch.zeros_like(new_inst)
                for c in cls_of_id[cls_of_id > 0].unique():
                    near = _neighbour_id(torch.where(cls_of_id[new_inst] == c, new_inst, torch.zeros_like(new_inst)))
                    pooled = torch.where(new_sem == c, near, pooled)
            else:
                pooled = _neighbour_id(new_inst)
            fill = open_ & (pooled > 0)
            if not fill.any():
                break
            new_inst[fill] = pooled[fill]
            new_sem[fill] = cls_of_id[pooled[fill]]
            open_ &= ~fill
    if no_id is not None:
        new_inst[no_id] = 0
    keep = occupied | (sem != FREE)                       # the union, so the trunk's own forecast stays scorable
    out_idx = keep.nonzero()
    i = tuple(out_idx.T)
    return dict(occ_loc=out_idx.cpu().numpy().astype(np.asarray(result['occ_loc']).dtype),
                sem_pred=new_sem[i].cpu().numpy().astype(np.asarray(result['sem_pred']).dtype),
                inst_pred=new_inst[i].cpu().numpy().astype(np.uint16),
                sem_pred_trunk=trunk[i].cpu().numpy().astype(np.asarray(result['sem_pred']).dtype))
