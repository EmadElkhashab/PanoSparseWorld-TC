"""SparseWorld-TC with the tube-query instance branch (Panoptic SparseWorld-TC, WP4).

The trunk (backbone, neck, SparseWorldHead) is the released model; the instance branch
(models/panoptic) reads its final anchor features and points. Stages (docs/panoptic_plan.md):
freeze_trunk=True trains only the branch (S1, S2); freeze_trunk=False with
freeze_backbone=True also fine-tunes the forecaster, adding its semantic loss (S3).
train_obj_anchors=True (with freeze_trunk=True) also trains the object anchors' start points and
features (WP5b, WP5c): the trunk's weights stay frozen, but the forecaster runs with gradients so
that they reach the anchors through it. The scene outputs stay exactly the released trunk's.
End to end (31 Oct): freeze_trunk=False with a trainable voxel_refiner and a head on its voxels
(needs_refined) trains all three together; the refiner runs once, and the head's losses reach it, scaled by the
head's refiner_grad (default 1; 0 keeps the refiner to its own losses).
Design 6's test (11 Nov): canvas_stage (models/panoptic/object_canvas.py) is a second stage of the refiner that reads
a canvas of the head's boxes; it trains alone, on a model that is frozen otherwise.
Design 6 (11 Nov): the same stage trained with the model, end to end as above (nothing frozen but the backbone): the
head's masks train on the forecast the stage corrected (CanvasStage.joint_refined).
"""
import copy

import torch
from mmdet.models import DETECTORS, build_head

from .sparse_world import SparseWorld


def keyframe_steps(fut_list):
    """Forecast keyframe steps as ints from the (possibly collated) fut_list."""
    return [int(f.flatten()[0]) if torch.is_tensor(f) else int(f) for f in fut_list]


@DETECTORS.register_module()
class SparseWorldPanoptic(SparseWorld):
    def __init__(self, instance_head=None, freeze_trunk=True, freeze_backbone=True, train_obj_anchors=False,
                 voxel_refiner=None, freeze_instance_head=False, freeze_refiner=False, canvas_stage=None, **kwargs):
        super().__init__(**kwargs)
        # no instance_head: the trunk's own instance tokens give the panoptic output (instance_tokens.py)
        self.instance_head = build_head(instance_head) if instance_head is not None else None
        # voxel_refiner (idea 2, 27 Oct): a learned voxel decoder that post-processes the panoptic output
        # (models/panoptic/voxel_refiner.py); freeze_instance_head trains it alone on a finished model
        self.voxel_refiner = build_head(voxel_refiner) if voxel_refiner is not None else None
        self.freeze_instance_head = freeze_instance_head and self.instance_head is not None
        # freeze_refiner: a trained refiner feeds a head that works on its voxels (VoxelMaskHead, needs_refined)
        self.freeze_refiner = freeze_refiner and self.voxel_refiner is not None
        self.canvas_stage = build_head(canvas_stage) if canvas_stage is not None else None
        # the stage trains alone on a frozen model (design 6's test), or with a model that trains end to end (design 6)
        frozen = freeze_trunk and self.freeze_refiner and self.freeze_instance_head
        joint = not freeze_trunk and self.voxel_refiner is not None and not self.freeze_refiner \
            and self.instance_head is not None and not self.freeze_instance_head
        assert self.canvas_stage is None or ((frozen or joint) and getattr(self.instance_head, 'needs_refined', False)), \
            'the canvas stage trains on a frozen trunk, refiner and head, or with all three trained end to end; ' \
            'the head reads the refined voxels'
        self.canvas_alone = self.canvas_stage is not None and frozen
        self.pts_bbox_head.transformer.decoder.return_query_feats = True
        if hasattr(self.instance_head, 'attach_decoder'):  # A9: the object anchors' own copy of the trunk's decoder
            self.instance_head.attach_decoder(copy.deepcopy(self.pts_bbox_head.transformer))
        self.freeze_trunk, self.freeze_backbone = freeze_trunk, freeze_backbone
        self.train_obj_anchors = freeze_trunk and train_obj_anchors
        for module in self._frozen():
            self.freeze(module)
        if self.train_obj_anchors:
            for embedding in (self.pts_bbox_head.obj_init_points, self.pts_bbox_head.obj_query_feat):
                embedding.weight.requires_grad = True

    def instances(self):
        """The module that gives the instances: a separate head, or the trunk's instance tokens."""
        return self.instance_head if self.instance_head is not None else \
            self.pts_bbox_head.transformer.decoder.instance_tokens

    def _frozen(self):
        head = ([self.instance_head] if self.freeze_instance_head else []) + \
            ([self.voxel_refiner] if self.freeze_refiner else [])
        if self.freeze_trunk:
            return [self.img_backbone, self.img_neck, self.pts_bbox_head] + head
        return ([self.img_backbone] if self.freeze_backbone else []) + head

    def train(self, mode=True):
        super().train(mode)
        for module in self._frozen():
            module.eval()  # frozen parts keep their eval behaviour (BN statistics, dropout)
        return self

    def forward_train(self, img_metas=None, img=None, voxel_semantics=None, voxel_instances=None,
                      mask_camera=None, fut2cur=None, fut_list=None, **kwargs):
        # labels arrive as one [B, X, Y, Z] tensor per frame; cat gives the trunk's frame-major order
        voxel_semantics = torch.cat(voxel_semantics, dim=0)
        voxel_instances = torch.cat(voxel_instances, dim=0)
        mask_camera = torch.cat(mask_camera, dim=0) if mask_camera is not None else None
        if self.freeze_trunk:
            with torch.no_grad():
                feats = self.extract_feat(img, img_metas)
            neck_feats = list(feats)  # the trunk's decoder regroups its list in place
            with torch.set_grad_enabled(self.train_obj_anchors):
                outs = self.pts_bbox_head(feats, img_metas, fut2cur, fut_list)
            losses = {}
        else:
            feats = self.extract_feat(img, img_metas)
            neck_feats = list(feats)
            outs = self.pts_bbox_head(feats, img_metas, fut2cur, fut_list)
            losses = self.pts_bbox_head.loss(voxel_semantics, mask_camera, outs)
        outs['fut2cur'] = fut2cur  # the planned ego transform per frame, for the branch's trajectory MLN (A5)
        # for a branch with its own decoder (A9): the neck's features, the frames and the camera mask
        outs.update(neck_feats=neck_feats, img_metas=img_metas, fut_list=fut_list, mask_camera=mask_camera,
                    gt_boxes=kwargs.get('gt_boxes'))  # box targets per frame (design 3's object tokens)
        if self.canvas_alone:  # design 6's test: the frozen model's forecast and boxes, the stage's losses
            with torch.no_grad():
                feats = self.voxel_refiner.features(outs)
                outs['refined'] = self.voxel_refiner.as_refined(*feats)  # the head's following layers read it
                tokens = self.instances().token_boxes(outs)
            losses.update(self.canvas_stage.loss(self.voxel_refiner, feats, tokens, voxel_semantics, mask_camera))
            return losses
        needs_refined = getattr(self.instances(), 'needs_refined', False)
        refiner_out = None
        if self.voxel_refiner is not None and not self.freeze_refiner:
            if needs_refined:  # one pass for the refiner's losses and the head's, which then train it too (31 Oct)
                refiner_out = self.voxel_refiner.features(outs)
            losses.update(self.voxel_refiner.loss(outs, voxel_semantics, mask_camera, kwargs.get('gt_seg_2d'),
                                                  kwargs.get('gt_depth_2d'),
                                                  logits=refiner_out[1:] if refiner_out is not None else None))
            if getattr(self.voxel_refiner, "loop_layers", ()):  # design 9r: also on earlier layers of the trunk's loop (18 Nov)
                losses.update(self.voxel_refiner.loop_loss(outs, voxel_semantics, mask_camera))
        if needs_refined and self.canvas_stage is not None:  # design 6: the head reads the stage's corrected forecast
            losses.update(self.canvas_stage.joint_refined(
                self.voxel_refiner, self.instances(), outs, refiner_out, voxel_semantics, mask_camera,
                grad=getattr(self.instances(), 'refiner_grad', 1.0)))
        elif needs_refined:  # the head's refiner_grad scales its gradient into the refiner (1 Nov)
            outs['refined'] = self.voxel_refiner.as_refined(
                *refiner_out, grad=getattr(self.instances(), 'refiner_grad', 1.0)) if refiner_out is not None \
                else self.voxel_refiner.refined(outs)
        if not self.freeze_instance_head:
            losses.update(self.instances().loss(outs, voxel_semantics, voxel_instances, keyframe_steps(fut_list)))
        return losses

    @torch.no_grad()
    def refined_for(self, outs):
        """What a head on the refined voxels reads at test time (VoxelRefiner.refined). With a canvas stage, the
        occupancy and classes are those of the arm the head's test_cfg names in canvas_arm (default: the stage's
        test_arm; None: the refiner's own). The refiner's features are computed once per sample and the head's boxes
        once per setting of the head's box options (boxes_key), and kept in outs, so several arms and decodings can
        be compared on one forward pass (infer_sweep.py)."""
        if 'refiner_feats' not in outs:
            outs['refiner_feats'] = self.voxel_refiner.features(outs)
        refined = self.voxel_refiner.as_refined(*outs['refiner_feats'])
        stage = self.canvas_stage
        arm = self.instances().test_cfg.get('canvas_arm', stage.test_arm) if stage is not None else None
        if arm is None:
            return refined
        head = self.instances()
        key = head.boxes_key() if hasattr(head, 'boxes_key') else ()  # the settings that change the boxes
        cache = outs.setdefault('token_boxes', {})
        if key not in cache:
            outs['refined'] = refined  # the head's following layers read the refiner's own forecast
            cache[key] = head.token_boxes(outs)
        return stage.refined(self.voxel_refiner, outs['refiner_feats'], cache[key], arm)

    def simple_test_pts(self, x, img_metas, fut2cur, fut_list, rescale=False):
        neck_feats = list(x)  # the trunk's decoder regroups its list in place
        outs = self.pts_bbox_head(x, img_metas, fut2cur, fut_list)
        results = self.pts_bbox_head.get_occ(outs, img_metas[0], rescale=rescale)
        for r in results:  # the trunk's own forecast, before the branch's merge may relabel voxels
            r['sem_pred_trunk'] = r['sem_pred'].copy()
        outs['fut2cur'] = fut2cur
        outs.update(neck_feats=neck_feats, img_metas=img_metas, fut_list=fut_list)
        cfg = self.pts_bbox_head.test_cfg
        on_refined = getattr(self.instances(), 'needs_refined', False)
        if on_refined:  # the head assigns its IDs on the refined voxels
            outs['refined'] = self.refined_for(outs)
            results = self.voxel_refiner.refine_occupancy(results, outs['refined'])
        results = self.instances().predict(outs, results, keyframe_steps(fut_list),
                                           ctr_dist_thr=cfg.get('ctr_dist_thr', 3.0),
                                           sem_score_thr=cfg.get('score_thr', 0.0))
        if self.voxel_refiner is not None and not on_refined:
            results = self.voxel_refiner.refine(outs, results)
        return results
