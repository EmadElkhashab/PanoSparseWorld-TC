import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import force_fp32, BaseModule
from mmcv.ops import knn, Voxelization
from mmcv.cnn import xavier_init
from mmdet.core import multi_apply
from mmdet.models import HEADS
from mmdet.models.utils import build_transformer
from mmdet.models.builder import build_head, build_loss
from .bbox.utils import decode_points
# from .utils import calc_dcd
# from .metrics import cd
# cham_loss = cd()
import math
# import time


@HEADS.register_module()
class SparseWorldHead(BaseModule):
    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query,
                 future_frames,
                 transformer=None,
                 pc_range=[],
                 empty_label=17,
                 voxel_size=[],
                 train_cfg=dict(),
                 test_cfg=dict(max_per_img=100),
                 loss_cls=dict(
                    type='FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_pts=dict(type='L1Loss'),  # dict(type='L1Loss'), loss_pts='dcd'
                 init_cfg=None,
                 use_can_bus=False,
                 num_obj_queries=0,
                 tube_embed=False,
                 instance_tokens=None,
                 sem_pull=None,
                 anchor_losses=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.num_query = num_query
        # WP5b: object anchors that run through the same layers after the scene anchors
        self.num_obj_queries = num_obj_queries
        # WP5: a zero-initialised embedding per scene-anchor index, so an index can carry an identity
        self.use_tube_embed = tube_embed
        self.future_frames = future_frames
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.empty_label = empty_label
        self.loss_cls = build_loss(loss_cls)
        # 'dcd': density-aware chamfer distance
        # if loss_pts == 'dcd':
        #     self.loss_pts = calc_dcd
        # else:
        # vanilla chamfer distance via pair-wise SmoothL1Loss
        self.loss_pts = build_loss(loss_pts)
        self.transformer = build_transformer(transformer)
        if instance_tokens is not None:  # Mask2Former queries inside the decoder's cycle
            self.transformer.decoder.instance_tokens = build_head(instance_tokens)
        # sem_pull = dict(weight, start, ramp) (anchor prototypes, 20 Oct): a Chamfer distance within each
        # class beside the class-blind one, so an anchor's points gather on voxels of its class
        self.sem_pull = sem_pull
        self._pull_weight = 0.0
        # anchor_losses = dict(occ_weight, cls_weight, occ_dist) (23 Oct, with transformer.anchor_class): train the
        # occupancy explicitly as "a correct voxel of its anchor's class" and the anchor's class towards its
        # points' class histogram, beside the focal loss on the composed scores
        self.anchor_losses = anchor_losses
        self._anchor_losses_on = anchor_losses is not None
        if sem_pull is not None:
            self.register_buffer('pull_iters', torch.zeros((), dtype=torch.long))
        self.num_refines = self.transformer.num_refines
        self.embed_dims = self.transformer.embed_dims
        self.voxel_generator = Voxelization(
            voxel_size=voxel_size,
            point_cloud_range=pc_range,
            max_num_points=10, 
            max_voxels=self.num_query * self.num_refines[-1],
            deterministic=False
        )

        # prepare scene
        pc_range = torch.tensor(pc_range)
        scene_size = pc_range[3:] - pc_range[:3]
        voxel_size = torch.tensor(voxel_size)
        voxel_num = (scene_size / voxel_size).long()
        self.register_buffer('pc_range', pc_range)
        self.register_buffer('scene_size', scene_size)
        self.register_buffer('voxel_size', voxel_size)
        self.register_buffer('voxel_num', voxel_num)

        self._init_layers()

        # use_can_bus for future prediction
        self.use_can_bus = use_can_bus
        if self.use_can_bus:
            self.can_bus_mlp = nn.Sequential(
                nn.Linear(18, self.embed_dims * 2),
                nn.LayerNorm(self.embed_dims * 2),
                nn.LeakyReLU(inplace=True),
                nn.Linear(self.embed_dims * 2, self.in_channels),
                nn.LayerNorm(self.in_channels),
                nn.LeakyReLU(inplace=True),
            )
            xavier_init(self.can_bus_mlp, distribution='uniform', bias=0.)

    def _init_layers(self):
        self.init_points = nn.Embedding(self.num_query, 3)
        nn.init.uniform_(self.init_points.weight, 0, 1)
        if self.num_obj_queries:
            self.obj_init_points = nn.Embedding(self.num_obj_queries, 3)
            nn.init.uniform_(self.obj_init_points.weight, 0, 1)
            self.obj_query_feat = nn.Embedding(self.num_obj_queries, self.embed_dims)
            nn.init.zeros_(self.obj_query_feat.weight)       # start like scene anchors (whose features start at 0)
            self.transformer.decoder.set_num_scene_queries(self.num_query)
        if self.use_tube_embed:
            self.tube_embed = nn.Embedding(self.num_query, self.embed_dims)
            nn.init.zeros_(self.tube_embed.weight)          # the trunk starts exactly as released

    def init_weights(self):
        self.transformer.init_weights()

    def forward(self, mlvl_feats, img_metas, fut2cur, fut_list):
        
        B, Q, = mlvl_feats[0].shape[0], self.num_query
        init_points = self.init_points.weight[None, :, None, :].repeat(B, 1, 1, 1)
        query_feat = init_points.new_zeros(B, Q, self.embed_dims)
        if self.use_tube_embed:
            query_feat = query_feat + self.tube_embed.weight[None]
        # query_feat = init_points.new_empty(B, Q, self.embed_dims).uniform_(0, 1)
        if self.num_obj_queries:  # object anchors after the scene anchors (WP5b)
            init_points = torch.cat(
                [init_points, self.obj_init_points.weight[None, :, None, :].repeat(B, 1, 1, 1)], dim=1)
            query_feat = torch.cat([query_feat, self.obj_query_feat.weight[None].repeat(B, 1, 1)], dim=1)

        cls_scores, refine_pts, *query_feats = self.transformer(
            init_points,
            query_feat,
            mlvl_feats,
            img_metas=img_metas,
            fut2cur=fut2cur,
            fut_list=fut_list,
        )
        query_feats = query_feats[0] if query_feats else None   # per layer, when the decoder returns them

        FT = len(fut2cur)
        init_points = init_points.repeat(FT, 1, 1, 1)
        outs = dict()
        if self.num_obj_queries:  # split: the scene part keeps the original keys
            outs.update(obj_cls_scores=[s[:, Q:] for s in cls_scores],
                        obj_refine_pts=[p[:, Q:] for p in refine_pts],
                        obj_query_feats=[f[:, Q:] for f in query_feats] if query_feats else None)
            init_points, cls_scores, refine_pts = init_points[:, :Q], [s[:, :Q] for s in cls_scores], \
                [p[:, :Q] for p in refine_pts]
            query_feats = [f[:, :Q] for f in query_feats] if query_feats else None
        outs.update(init_points=init_points,
                    all_cls_scores=cls_scores,
                    all_refine_pts=refine_pts,
                    query_feat=query_feats[-1] if query_feats else None,
                    all_query_feats=query_feats)
        return outs

    def get_dis_weight(self, pts):
        max_dist = torch.sqrt(
            self.scene_size[0] ** 2 + self.scene_size[1] ** 2)
        centers = (self.pc_range[:3] + self.pc_range[3:]) / 2
        dist = (pts - centers[None, ...])[..., :2]
        dist = torch.norm(dist, dim=-1)
        return dist / max_dist + 1
    
    def discretize(self, pts, clip=True, decode=False):
        loc = torch.floor((pts - self.pc_range[:3]) / self.voxel_size)
        if clip:
            loc[..., 0] = loc[..., 0].clamp(0, self.voxel_num[0] - 1)
            loc[..., 1] = loc[..., 1].clamp(0, self.voxel_num[1] - 1)
            loc[..., 2] = loc[..., 2].clamp(0, self.voxel_num[2] - 1)

        return loc.long() if not decode else \
            (loc + 0.5) * self.voxel_size + self.pc_range[:3]

    @torch.no_grad()
    def _get_target_single(self, refine_pts, gt_points, gt_masks, gt_labels):
        # knn to apply Chamfer distance
        gt_paired_idx = knn(1, refine_pts[None, ...], gt_points[None, ...])
        gt_paired_idx = gt_paired_idx.permute(0, 2, 1).squeeze().long()  # [num_gt_pts]
        pred_paired_idx = knn(1, gt_points[None, ...], refine_pts[None, ...])
        pred_paired_idx = pred_paired_idx.permute(0, 2, 1).squeeze().long()  # [num_pred_pts]
        gt_paired_pts = refine_pts[gt_paired_idx]  # [num_gt_pts]
        pred_paired_pts = gt_points[pred_paired_idx]  # [num_pred_pts]

        # cls assignment
        refine_pts_labels = gt_labels[pred_paired_idx]  # [num_pred_pts]
        cls_weights = self.train_cfg.get('cls_weights', [1] * self.num_classes)
        cls_weights = refine_pts.new_tensor(cls_weights)  # [17]
        label_weights = cls_weights * \
            self.get_dis_weight(pred_paired_pts)[..., None]  # [num_pred_pts, 17]

        # gt side assignment
        empty_dist_thr = self.train_cfg.get('empty_dist_thr', 0.2)
        empty_weights = self.train_cfg.get('empty_weights', 5)

        gt_pts_weights = refine_pts.new_ones(gt_paired_pts.shape[0])
        dist = torch.norm(gt_points - gt_paired_pts, dim=-1)
        mask = (dist > empty_dist_thr) & gt_masks  # [num_gt_pts]
        gt_pts_weights[mask] = empty_weights  # [num_gt_pts]

        rare_classes = self.train_cfg.get('rare_classes', [0, 2, 5, 8])
        # others, bicycle, construction_vehicle, traffic_cone
        rare_weights = self.train_cfg.get('rare_weights', 10)
        for cls_idx in rare_classes:
            mask = (gt_labels == cls_idx) & gt_masks
            gt_pts_weights[mask] = gt_pts_weights[mask].clamp(min=rare_weights)

        return (refine_pts_labels, gt_paired_idx, pred_paired_idx, label_weights, 
                gt_pts_weights)
    
    def get_targets(self):
        # To instantiate the abstract method
        pass

    def loss_single(self,
                    cls_scores,
                    refine_pts,
                    gt_points_list,
                    gt_masks_list,
                    gt_labels_list):
        # start_time_loss = time.perf_counter()
        num_imgs = cls_scores.size(0) # B
        num_points = cls_scores.shape[-2]  # points per anchor in this layer
        cls_scores = cls_scores.reshape(num_imgs, -1, self.num_classes)
        refine_pts = refine_pts.reshape(num_imgs, -1, 3)
        refine_pts = decode_points(refine_pts, self.pc_range)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        refine_pts_list = [refine_pts[i] for i in range(num_imgs)]

        # ######### prepare for dcd_loss ########
        # start_time_loss = time.perf_counter()
        # pred_pts = torch.cat(refine_pts_list)
        # gt_pts = torch.cat(gt_points_list)
        # dist1, dist2, idx1, idx2 = cham_loss(gt_pts.unsqueeze(0), pred_pts.unsqueeze(0))
        # elapsed_loss = time.perf_counter() - start_time_loss
        # print(f'runtime of calculating cham_loss: {elapsed_loss} s')
        # dist1 = torch.sqrt(dist1).squeeze(0)
        # dist2 = torch.sqrt(dist2).squeeze(0)
        # idx1 = idx1.squeeze(0)  # [num_gt_pts]
        # idx2 = idx2.squeeze(0)  # [num_pred_pts]

        # ## cls assignment
        # gt_labels = torch.cat(gt_labels_list)
        # labels = gt_labels[idx2]
        # cls_weights = self.train_cfg.get('cls_weights', [1] * self.num_classes)
        # cls_weights = refine_pts.new_tensor(cls_weights)  # [17]
        # pred_paired_pts = gt_pts[idx2]
        # label_weights = cls_weights * \
        #     self.get_dis_weight(pred_paired_pts)[..., None]  # [num_pred_pts, 17]

        # ## gt side assignment
        # empty_dist_thr = self.train_cfg.get('empty_dist_thr', 0.2)
        # empty_weights = self.train_cfg.get('empty_weights', 5)
        # gt_paired_pts = pred_pts[idx1]
        # gt_masks = torch.cat(gt_masks_list)

        # gt_pts_weights = refine_pts.new_ones(gt_paired_pts.shape[0])
        # ## dist = torch.norm(gt_pts - gt_paired_pts, dim=-1)  # torch.sqrt(dist1)
        # mask = (dist1 > empty_dist_thr) & gt_masks  # [num_gt_pts]
        # gt_pts_weights[mask] = empty_weights  # [num_gt_pts]

        # rare_classes = self.train_cfg.get('rare_classes', [0, 2, 5, 8])
        # ## others, bicycle, construction_vehicle, traffic_cone
        # rare_weights = self.train_cfg.get('rare_weights', 10)
        # for cls_idx in rare_classes:
        #     mask = (gt_labels == cls_idx) & gt_masks
        #     gt_pts_weights[mask] = gt_pts_weights[mask].clamp(min=rare_weights)
        # ######### prepare for dcd_loss ########
        
        # start_time_knn = time.perf_counter()
        (labels_list, gt_paired_idx_list, pred_paired_idx_list, cls_weights,
         gt_pts_weights) = multi_apply(
             self._get_target_single, refine_pts_list, gt_points_list, 
             gt_masks_list, gt_labels_list)
        # elapsed_knn = time.perf_counter() - start_time_knn
        # print(f'runtime of calculating loss_knn: {elapsed_knn} s')
        
        gt_paired_pts, pred_paired_pts= [], []
        for i in range(num_imgs):
            gt_paired_pts.append(refine_pts_list[i][gt_paired_idx_list[i]])
            pred_paired_pts.append(gt_points_list[i][pred_paired_idx_list[i]])

        # concatenate all results from different samples
        cls_scores = torch.cat(cls_scores_list)
        labels = torch.cat(labels_list)
        cls_weights = torch.cat(cls_weights)
        gt_pts = torch.cat(gt_points_list)
        gt_paired_pts = torch.cat(gt_paired_pts)
        gt_pts_weights = torch.cat(gt_pts_weights)
        pred_pts = torch.cat(refine_pts_list)
        pred_paired_pts = torch.cat(pred_paired_pts)

        # calculate loss cls
        loss_cls = self.loss_cls(cls_scores,
                                 labels,
                                 weight=cls_weights,  # cls_weights, label_weights
                                 avg_factor=cls_scores.shape[0])
        if self._anchor_losses_on:
            loss_cls = loss_cls + sum(self.anchor_class_losses(
                cls_scores, labels, pred_pts, torch.cat(pred_paired_pts) if isinstance(pred_paired_pts, list)
                else pred_paired_pts, num_points))
        
        # calculate loss pts
        # start_time_pts = time.perf_counter()
        loss_pts = pred_pts.new_tensor(0)
        # loss_pts += (gt_pts_weights * dist1).mean() + dist2.mean()
        
        # x = pred_pts.unsqueeze(0)
        # gt = gt_pts.unsqueeze(0)
        # start_time_dcd = time.perf_counter()
        # loss_dcd = calc_dcd(x, gt, alpha=40, n_lambda=0.2, non_reg=True).squeeze(0)
        # print(f'loss_dcd: {loss_dcd}')
        # elapsed_dcd = time.perf_counter() - start_time_dcd
        # print(f'runtime of calculating loss_dcd: {elapsed_dcd} s')

        loss_pts += self.loss_pts(gt_pts,
                                  gt_paired_pts,
                                  weight=gt_pts_weights[..., None],
                                  avg_factor=gt_pts.shape[0])
        loss_pts += self.loss_pts(pred_pts, 
                                  pred_paired_pts,
                                  avg_factor=pred_pts.shape[0])
        if self._pull_weight > 0:
            loss_pts = loss_pts + self._pull_weight * sum(
                self.class_chamfer(p, c, g, l) for p, c, g, l in
                zip(refine_pts_list, cls_scores_list, gt_points_list, gt_labels_list)) / num_imgs

        # elapsed_loss = time.perf_counter() - start_time_loss
        # print(f'runtime of calculating loss: {elapsed_loss} s')

        return loss_cls, loss_pts
    
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self, voxel_semantics, mask_camera, preds_dicts):
        # voxelsemantics [B, X200, Y200, Z16] unocuupied=17
        init_points = preds_dicts['init_points']
        all_cls_scores = preds_dicts['all_cls_scores']  # 6, [B, Q, _, 17], B=8*FT
        all_refine_pts = preds_dicts['all_refine_pts']  # 6, [B, Q, _, 3]

        num_dec_layers = len(all_cls_scores)  # 6 layers
        if self.sem_pull is not None and self.training:
            self.pull_iters += 1
        if self.sem_pull is not None:
            step = int(self.pull_iters) - self.sem_pull.get('start', 0)
            ramp = self.sem_pull.get('ramp', 0)
            self._pull_weight = self.sem_pull['weight'] * (min(1.0, max(0.0, step / ramp)) if ramp > 0 else float(step >= 0))
        gt_points_list, gt_masks_list, gt_labels_list = \
            self.get_sparse_voxels(voxel_semantics, mask_camera)
        all_gt_points_list = [gt_points_list for _ in range(num_dec_layers)]
        all_gt_masks_list = [gt_masks_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]

        losses_cls, losses_pts = multi_apply(
            self.loss_single, all_cls_scores, all_refine_pts, 
            all_gt_points_list, all_gt_masks_list, all_gt_labels_list)

        loss_dict = dict()
        # loss of init_points
        if init_points is not None:
            pseudo_scores = init_points.new_zeros(
                *init_points.shape[:-1], self.num_classes)
            weight, self._pull_weight = self._pull_weight, 0.0   # the start points have no classes
            on, self._anchor_losses_on = self._anchor_losses_on, False
            _, init_loss_pts = self.loss_single(
                pseudo_scores, init_points, gt_points_list, 
                gt_masks_list, gt_labels_list)
            self._pull_weight, self._anchor_losses_on = weight, on
            loss_dict['init_loss_pts'] = init_loss_pts

        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_pts'] = losses_pts[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_pts_i in zip(losses_cls[:-1], losses_pts[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_pts'] = loss_pts_i
            num_dec_layer += 1
        return loss_dict
    
    def anchor_class_losses(self, cls_scores, labels, pts, paired, num_points):
        """anchor_class's own losses: the occupancy (the sum of a point's class scores, sigmoid(o)) against
        whether the point is a correct voxel of its anchor's class (its nearest true voxel within occ_dist and
        of that class), and each anchor's class distribution against the class histogram of its points near a
        voxel (soft cross-entropy). cls_scores [N, C] logits, labels [N] its nearest voxel's class, pts and
        paired [N, 3] (m), anchors are consecutive runs of num_points."""
        cfg = self.anchor_losses
        q = cls_scores.float().sigmoid()
        occ = q.sum(-1).clamp(1e-6, 1 - 1e-6)                                         # [N]
        pi = (q / occ[:, None]).view(-1, num_points, q.shape[-1]).mean(1)               # [N / P, C]
        near = (pts - paired).norm(dim=-1) <= cfg.get('occ_dist', 0.6)
        anchor_cls = pi.detach().argmax(-1).repeat_interleave(num_points)
        l_occ = F.binary_cross_entropy(occ, (near & (labels == anchor_cls)).float())
        hist = (F.one_hot(labels, q.shape[-1]).float() * near[:, None]).view(-1, num_points, q.shape[-1]).sum(1)
        has = hist.sum(-1) > 0
        l_cls = (-(hist[has] / hist[has].sum(-1, keepdim=True) * torch.log(pi[has].clamp(min=1e-6))).sum(-1).mean()
                 if has.any() else occ.sum() * 0)
        return cfg.get('occ_weight', 1.0) * l_occ, cfg.get('cls_weight', 1.0) * l_cls

    def class_chamfer(self, pts, cls_scores, gt_points, gt_labels):
        """Chamfer distance within each class: every predicted point to the nearest true voxel of its
        class (the argmax of its scores; with anchor_class, its anchor's class) and every true voxel to
        the nearest predicted point of its class. One knn per direction: each class is moved far along z,
        so neighbours are always of the same class; pairs across classes (a class missing on one side)
        are dropped. pts [N, 3] m, cls_scores [N, C], gt_points [M, 3] m, gt_labels [M]."""
        labels = cls_scores.detach().argmax(-1)
        lift = lambda x, c: x + torch.stack([torch.zeros_like(c), torch.zeros_like(c), c], -1).to(x) * 1000.0
        p, g = lift(pts.detach(), labels).contiguous(), lift(gt_points, gt_labels).contiguous()
        to_gt = knn(1, g[None], p[None]).reshape(-1).long()      # nearest true voxel of each point
        to_pred = knn(1, p[None], g[None]).reshape(-1).long()    # nearest point of each true voxel
        ok_p, ok_g = gt_labels[to_gt] == labels, labels[to_pred] == gt_labels
        loss = pts.sum() * 0
        if ok_p.any():
            loss = loss + self.loss_pts(pts[ok_p], gt_points[to_gt[ok_p]], avg_factor=int(ok_p.sum()))
        if ok_g.any():
            loss = loss + self.loss_pts(gt_points[ok_g], pts[to_pred[ok_g]], avg_factor=int(ok_g.sum()))
        return loss

    def get_occ(self, pred_dicts, img_metas, rescale=False):
        all_cls_scores = pred_dicts['all_cls_scores']
        all_refine_pts = pred_dicts['all_refine_pts']
        cls_scores = all_cls_scores[-1].sigmoid()  # torch.Size([B, 600, 128, 17])
        if self.test_cfg.get('occupancy') == 'anchor':
            # anchor_class (22 Oct): a point's class scores are occupancy x its anchor's class probability,
            # so an anchor unsure between two classes would drop even its certain points. Decode them as
            # occupancy (the sum over classes) on the anchor's most likely class instead.
            cls_scores = cls_scores.sum(-1, keepdim=True) * F.one_hot(
                cls_scores.argmax(-1), cls_scores.shape[-1]).to(cls_scores)
        refine_pts = all_refine_pts[-1]  # torch.Size([B, 600, 128, 3])

        batch_size = refine_pts.shape[0]  # B = len([0, 2, 4, 6])
        ctr_dist_thr = self.test_cfg.get('ctr_dist_thr', 3.)  # 3.0
        score_thr = self.test_cfg.get('score_thr', 0.)  # 0.5

        result_list = []
        for i in range(batch_size):
            refine_pt, cls_score = refine_pts[i], cls_scores[i]
            refine_pt = decode_points(refine_pt, self.pc_range)

            # filter weak points by distance and score
            centers = refine_pt.mean(dim=1, keepdim=True)  # [600, 1, 3]
            ctr_dists = torch.norm(refine_pt - centers, dim=-1)  # [Q, P], [600, 128]
            mask_dist = ctr_dists < ctr_dist_thr
            mask_score = (cls_score > score_thr).any(dim=-1)
            mask = mask_dist & mask_score
            refine_pt = refine_pt[mask]
            cls_score = cls_score[mask]

            pts = torch.cat([refine_pt, cls_score], dim=-1)
            pts_infos, voxels, num_pts = self.voxel_generator(pts)
            voxels = torch.flip(voxels, [1]).long()
            pts, scores = pts_infos[..., :3], pts_infos[..., 3:]
            scores = scores.sum(dim=1) / num_pts[..., None]

            if self.test_cfg.get('padding', True):
                occ = scores.new_zeros((self.voxel_num[0], self.voxel_num[1], 
                                        self.voxel_num[2], self.num_classes))
                occ[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = scores
                occ = occ.permute(3, 0, 1, 2).unsqueeze(0)
                # padding
                dilated_occ = F.max_pool3d(occ, 3, stride=1, padding=1)
                eroded_occ = -F.max_pool3d(-dilated_occ, 3, stride=1, padding=1)
                # repalce with original occ prediction
                original_mask = (occ > score_thr).any(dim=1, keepdim=True)
                original_mask = original_mask.expand_as(eroded_occ)
                eroded_occ[original_mask] = occ[original_mask]
                # sparse dense occ
                eroded_occ = eroded_occ.squeeze(0).permute(1, 2, 3, 0)
                voxels = torch.nonzero((eroded_occ > score_thr).any(dim=-1))
                scores = eroded_occ[voxels[:, 0], voxels[:, 1], voxels[:, 2], :]

            labels = scores.argmax(dim=-1)
            result_list.append(dict(
                sem_pred=labels.detach().cpu().numpy(),
                occ_loc=voxels.detach().cpu().numpy()))

        return result_list
    
    def get_sparse_voxels(self, voxel_semantics, mask_camera):
        B, W, H, Z = voxel_semantics.shape
        device = voxel_semantics.device
        voxel_semantics = voxel_semantics.long()

        x = torch.arange(0, W, dtype=torch.float32, device=device)
        x = (x + 0.5) / W * self.scene_size[0] + self.pc_range[0]
        y = torch.arange(0, H, dtype=torch.float32, device=device)
        y = (y + 0.5) / H * self.scene_size[1] + self.pc_range[1]
        z = torch.arange(0, Z, dtype=torch.float32, device=device)
        z = (z + 0.5) / Z * self.scene_size[2] + self.pc_range[2]

        xx = x[:, None, None].expand(W, H, Z)
        yy = y[None, :, None].expand(W, H, Z)
        zz = z[None, None, :].expand(W, W, Z)
        coors = torch.stack([xx, yy, zz], dim=-1) # actual space

        gt_points, gt_masks, gt_labels = [], [], []
        for i in range(B):
            mask = voxel_semantics[i] != self.empty_label
            gt_points.append(coors[mask])
            gt_masks.append(mask_camera[i][mask]) # camera mask and not empty
            gt_labels.append(voxel_semantics[i][mask])
        
        return gt_points, gt_masks, gt_labels
