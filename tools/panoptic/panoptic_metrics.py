"""Panoptic occupancy forecasting metrics for Panoptic SparseWorld-TC.
 
Implements, on voxel grids:
  * PQ / SQ / RQ per class and per horizon (Kirillov et al., panoptic quality)
  * VPQ: PQ accumulated over a forecast sequence where a match only counts
    if the predicted instance ID stays consistent over time (FIERY, Hu et al. 2021).
    An ID switch is counted as one false positive plus one false negative,
    as in FIERY's reference implementation.
  * AP at IoU thresholds 0.1 / 0.2 / 0.3 per frame (GUIDE / LighTROcc protocol),
    confidence-ranked greedy matching, COCO-style 101-point interpolation.
  * ID switches per GT instance.
  * OccSTQ (TrackOcc, Chen et al. 2025, after STQ of STEP, Weber et al. 2021), with no
    IoU threshold and no matching. OccAQ: for every GT track, the sum over the predicted
    tracks it overlaps of TPA * IoU (TPA: the voxels they share over the sequence),
    divided by the track's size, averaged over all GT tracks. Tracks are the thing voxels
    with an ID, whatever their class (misclassification only costs OccSQ); predictions on
    GT void are dropped. OccSQ: mIoU over classes 0-16, as Occ3D's. OccSTQ =
    sqrt(OccAQ * OccSQ). Per horizon both use that frame alone; overall, OccAQ uses each
    whole sequence and OccSQ all frames.

Not here yet: RayPQ (needs SparseOcc's ray casting).
 
Conventions (Occ3D-nuScenes):
  sem   int array (X, Y, Z): class per voxel, 17 = free.
  inst  int array (X, Y, Z): instance ID, 0 = none. GT IDs are unique per scene,
        so the same object keeps its ID in every frame. Predicted IDs must be
        consistent within a sequence for VPQ to reward them.
  valid bool array (X, Y, Z): voxels to evaluate (e.g. Occ3D mask_camera);
        voxels outside are ignored for both GT and prediction.
  GT thing voxels without an instance (inst == 0) are void: they are ignored,
  and a predicted segment lying mostly (> 50%) in void is not a false positive.
 
Segment rules:
  * Stuff: one segment per stuff class per frame (voxels with that class).
  * GT things: one segment per instance ID among thing-class voxels.
  * Predicted things: one segment per instance ID among thing-class voxels;
    its class is the majority class of its voxels. Thing voxels without an
    ID are left unlabeled (they neither help nor hurt PQ).
  * Class 0 (others) and free space form no segments by default.
"""
from __future__ import annotations
 
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union
 
import numpy as np
 
OCC3D_CLASSES = (
    "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
    "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
    "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
    "vegetation", "free",
)
THING_CLASSES = tuple(range(1, 11))   # barrier ... truck (Panoptic nuScenes things)
STUFF_CLASSES = tuple(range(11, 17))  # driveable_surface ... vegetation
FREE_CLASS = 17
NUM_CLASSES = 18
 
ArrayLike = Union[np.ndarray, Sequence]
 
 
@dataclass
class Segments:
    """Segments of one frame. Index 0 is reserved (no segment)."""
 
    seg: np.ndarray    # (N,) int64 flat map: 0 none, -1 void (GT only), k > 0 segment k
    cls: np.ndarray    # (S,) class per segment, cls[0] = -1
    inst: np.ndarray   # (S,) instance ID per segment (0 for stuff)
    area: np.ndarray   # (S,) voxel count per segment
    is_thing: np.ndarray  # (S,) bool
 
 
def extract_segments(
    sem: ArrayLike,
    inst: ArrayLike,
    valid: Optional[ArrayLike] = None,
    things: Sequence[int] = THING_CLASSES,
    stuff: Sequence[int] = STUFF_CLASSES,
    is_gt: bool = True,
    num_classes: int = NUM_CLASSES,
) -> Segments:
    sem = np.asarray(sem).reshape(-1).astype(np.int64)
    inst = np.asarray(inst).reshape(-1).astype(np.int64)
    if sem.shape != inst.shape:
        raise ValueError(f"sem and inst shapes differ: {sem.shape} vs {inst.shape}")
    if valid is None:
        valid = np.ones(sem.shape, dtype=bool)
    else:
        valid = np.asarray(valid).reshape(-1).astype(bool)
        if valid.shape != sem.shape:
            raise ValueError("valid mask shape differs from sem")
 
    seg = np.zeros(sem.shape, dtype=np.int64)
    cls_list: List[int] = [-1]
    inst_list: List[int] = [0]
    thing_list: List[bool] = [False]
 
    # Stuff: one segment per class.
    for c in stuff:
        m = valid & (sem == c)
        if m.any():
            cls_list.append(int(c))
            inst_list.append(0)
            thing_list.append(False)
            seg[m] = len(cls_list) - 1
 
    # Things: one segment per instance ID.
    thing_vox = valid & np.isin(sem, np.asarray(things, dtype=np.int64))
    if is_gt:
        seg[thing_vox & (inst <= 0)] = -1  # void
    labeled = thing_vox & (inst > 0)
    if labeled.any():
        ids, inverse = np.unique(inst[labeled], return_inverse=True)
        # Majority class per instance.
        counts = np.bincount(
            inverse * num_classes + sem[labeled], minlength=len(ids) * num_classes
        ).reshape(len(ids), num_classes)
        maj = counts.argmax(axis=1)
        offset = len(cls_list)
        seg[labeled] = offset + inverse
        cls_list.extend(int(c) for c in maj)
        inst_list.extend(int(i) for i in ids)
        thing_list.extend([True] * len(ids))
 
    n_seg = len(cls_list)
    area = np.bincount(seg[seg > 0], minlength=n_seg).astype(np.int64)
    return Segments(
        seg=seg,
        cls=np.asarray(cls_list, dtype=np.int64),
        inst=np.asarray(inst_list, dtype=np.int64),
        area=area,
        is_thing=np.asarray(thing_list, dtype=bool),
    )
 
 
def _overlaps(gt: Segments, pr: Segments):
    """Intersections, void-aware IoU for every overlapping (gt, pred) pair."""
    g, p = gt.seg, pr.seg
    both = (g > 0) & (p > 0)
    n_pr = len(pr.cls)
    keys = g[both] * n_pr + p[both]
    uniq, inter = np.unique(keys, return_counts=True)
    gi, pi = uniq // n_pr, uniq % n_pr
    void_overlap = np.bincount(p[(g == -1) & (p > 0)], minlength=n_pr)
    union = gt.area[gi] + (pr.area[pi] - void_overlap[pi]) - inter
    iou = inter / np.maximum(union, 1)
    return gi, pi, iou, void_overlap
 
 
def _association(g_ids: np.ndarray, p_ids: np.ndarray, pair_g: np.ndarray, pair_p: np.ndarray) -> Tuple[float, int]:
    """OccAQ's terms: the sum over GT tracks of sum_p TPA * IoU / |g|, and the number of GT tracks.

    g_ids / p_ids: the track ID of every GT / predicted track voxel; pair_g / pair_p: both
    IDs of every voxel that is in a track of each.
    """
    gu, g_size = np.unique(g_ids, return_counts=True)
    if not len(gu) or not len(pair_g):
        return 0.0, len(gu)
    pu, p_size = np.unique(p_ids, return_counts=True)
    n = int(pu[-1]) + 1
    keys, tpa = np.unique(pair_g * n + pair_p, return_counts=True)
    gi, pi = np.searchsorted(gu, keys // n), np.searchsorted(pu, keys % n)
    score = tpa * tpa / (g_size[gi] + p_size[pi] - tpa)
    return float((np.bincount(gi, weights=score, minlength=len(gu)) / g_size).sum()), len(gu)


def _ap_101(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    """COCO-style 101-point interpolated AP."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = tps[order].astype(np.float64)
    fp = 1.0 - tp
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-12)
    # Make precision monotonically non-increasing.
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    rec_points = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, rec_points, side="left")
    prec_at = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(prec_at.mean())
 
 
class _PQCounter:
    def __init__(self, num_classes: int):
        self.tp = np.zeros(num_classes)
        self.fp = np.zeros(num_classes)
        self.fn = np.zeros(num_classes)
        self.iou = np.zeros(num_classes)

    def add(self, other: "_PQCounter") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.iou += other.iou
 
    def summary(self, classes: Sequence[int]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        pq_c, sq_c, rq_c = [], [], []
        for c in classes:
            denom = self.tp[c] + 0.5 * self.fp[c] + 0.5 * self.fn[c]
            if denom == 0:
                continue  # class absent in GT and prediction
            pq_c.append(self.iou[c] / denom)
            sq_c.append(self.iou[c] / self.tp[c] if self.tp[c] > 0 else 0.0)
            rq_c.append(self.tp[c] / denom)
        out["PQ"] = float(np.mean(pq_c)) if pq_c else float("nan")
        out["SQ"] = float(np.mean(sq_c)) if sq_c else float("nan")
        out["RQ"] = float(np.mean(rq_c)) if rq_c else float("nan")
        return out
 
    def per_class(self, classes: Sequence[int], names: Sequence[str]) -> Dict[str, float]:
        res = {}
        for c in classes:
            denom = self.tp[c] + 0.5 * self.fp[c] + 0.5 * self.fn[c]
            if denom > 0:
                res[names[c]] = float(self.iou[c] / denom)
        return res
 
 
class PanopticForecastEvaluator:
    """Accumulates panoptic forecasting metrics over sequences.
 
    Example:
        ev = PanopticForecastEvaluator()
        for seq in val_set:
            ev.add_sequence(pred_sem, pred_inst, gt_sem, gt_inst, valid,
                            horizons=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                            pred_scores=scores)   # {inst_id: confidence}
        results = ev.compute()
    """
 
    def __init__(
        self,
        things: Sequence[int] = THING_CLASSES,
        stuff: Sequence[int] = STUFF_CLASSES,
        num_classes: int = NUM_CLASSES,
        class_names: Sequence[str] = OCC3D_CLASSES,
        iou_threshold: float = 0.5,
        ap_thresholds: Sequence[float] = (0.1, 0.2, 0.3),
        class_agnostic_ap: bool = True,
    ):
        self.things = tuple(things)
        self.stuff = tuple(stuff)
        self.num_classes = num_classes
        self.names = tuple(class_names)
        self.thr = iou_threshold
        self.ap_thresholds = tuple(ap_thresholds)
        self.class_agnostic_ap = class_agnostic_ap
        self.pq: Dict[object, _PQCounter] = {}
        self.vpq = _PQCounter(num_classes)
        self.ap_records: Dict[object, Dict[float, List[Tuple[float, int]]]] = {}
        self.ap_ngt: Dict[object, int] = {}
        self.id_switches = 0
        self.gt_tracks = 0
        self.conf: Dict[object, np.ndarray] = {}  # per horizon: GT class x predicted class, valid voxels
        self.aq: Dict[object, List[float]] = {}  # per horizon: [OccAQ's sum, GT tracks], frame by frame
        self.aq_seq = [0.0, 0]  # the same over whole sequences
 
    # ------------------------------------------------------------------ frames
    def _frame(self, gt: Segments, pr: Segments, horizon, scores: Mapping[int, float]):
        gi, pi, iou, void_overlap = _overlaps(gt, pr)
        same = gt.cls[gi] == pr.cls[pi]
        ok = (iou > self.thr) & same
        matches = list(zip(gi[ok].tolist(), pi[ok].tolist(), iou[ok].tolist()))
 
        # Per-frame PQ.
        pqc = self.pq.setdefault(horizon, _PQCounter(self.num_classes))
        matched_g, matched_p = set(), set()
        for g, p, v in matches:
            c = gt.cls[g]
            pqc.tp[c] += 1
            pqc.iou[c] += v
            matched_g.add(g)
            matched_p.add(p)
        for g in range(1, len(gt.cls)):
            if g not in matched_g:
                pqc.fn[gt.cls[g]] += 1
        for p in range(1, len(pr.cls)):
            if p in matched_p or pr.area[p] == 0:
                continue
            if void_overlap[p] / pr.area[p] > 0.5:
                continue  # mostly void: not a false positive
            pqc.fp[pr.cls[p]] += 1
 
        # AP at loose IoU thresholds (things only).
        self._ap_frame(gt, pr, gi, pi, iou, void_overlap, horizon, scores)
        return matches, matched_g, matched_p, void_overlap
 
    def _ap_frame(self, gt, pr, gi, pi, iou, void_overlap, horizon, scores):
        recs = self.ap_records.setdefault(horizon, {t: [] for t in self.ap_thresholds})
        gt_things = [g for g in range(1, len(gt.cls)) if gt.is_thing[g]]
        self.ap_ngt[horizon] = self.ap_ngt.get(horizon, 0) + len(gt_things)
        pr_things = [
            p for p in range(1, len(pr.cls))
            if pr.is_thing[p] and pr.area[p] > 0 and void_overlap[p] / pr.area[p] <= 0.5
        ]
        if not pr_things:
            return
        # IoU lookup for thing pairs.
        pair_iou: Dict[Tuple[int, int], float] = {}
        for g, p, v in zip(gi.tolist(), pi.tolist(), iou.tolist()):
            if gt.is_thing[g] and pr.is_thing[p]:
                if self.class_agnostic_ap or gt.cls[g] == pr.cls[p]:
                    pair_iou[(g, p)] = v
        order = sorted(pr_things, key=lambda p: -float(scores.get(int(pr.inst[p]), 1.0)))
        for t in self.ap_thresholds:
            used = set()
            for p in order:
                best_g, best_v = None, t
                for g in gt_things:
                    if g in used:
                        continue
                    v = pair_iou.get((g, p), 0.0)
                    if v >= best_v:
                        best_g, best_v = g, v
                hit = best_g is not None
                if hit:
                    used.add(best_g)
                recs[t].append((float(scores.get(int(pr.inst[p]), 1.0)), int(hit)))

    def _stq_frame(self, gs, gi, ps, pi, valid, horizon):
        """OccSQ's confusion and OccAQ's terms for one frame; returns its track voxels for the sequence."""
        gs, gi, ps, pi = (np.asarray(a).reshape(-1).astype(np.int64) for a in (gs, gi, ps, pi))
        v = np.ones(gs.shape, dtype=bool) if valid is None else np.asarray(valid).reshape(-1).astype(bool)
        k = self.num_classes
        conf = self.conf.setdefault(horizon, np.zeros((k, k), dtype=np.int64))
        conf += np.bincount(gs[v] * k + ps[v], minlength=k * k).reshape(k, k)
        things = np.asarray(self.things, dtype=np.int64)
        g_thing = v & np.isin(gs, things)
        g_trk = g_thing & (gi > 0)
        p_trk = v & np.isin(ps, things) & (pi > 0) & ~(g_thing & (gi <= 0))  # not on GT void
        both = g_trk & p_trk
        trk = (gi[g_trk], pi[p_trk], gi[both], pi[both])
        acc = self.aq.setdefault(horizon, [0.0, 0])
        s, n = _association(*trk)
        acc[0] += s
        acc[1] += n
        return trk

    def _stq(self, conf: np.ndarray, aq_sum: float, n_tracks: int) -> Dict[str, float]:
        inter = np.diag(conf).astype(np.float64)
        union = conf.sum(0) + conf.sum(1) - inter
        iou = np.delete(inter / np.where(union > 0, union, np.nan), FREE_CLASS)  # NaN: class absent
        sq = float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")
        aq = aq_sum / n_tracks if n_tracks else float("nan")
        return {"OccSTQ": float(np.sqrt(aq * sq)), "OccAQ": float(aq), "OccSQ": sq}
 
    # --------------------------------------------------------------- sequences
    def add_sequence(
        self,
        pred_sem: Sequence[ArrayLike],
        pred_inst: Sequence[ArrayLike],
        gt_sem: Sequence[ArrayLike],
        gt_inst: Sequence[ArrayLike],
        valid: Optional[Sequence[Optional[ArrayLike]]] = None,
        horizons: Optional[Sequence[object]] = None,
        pred_scores: Optional[Union[Mapping[int, float], Sequence[Mapping[int, float]]]] = None,
    ) -> None:
        """Add one forecast sequence (current frame plus future frames).
 
        pred_scores: one {instance_id: confidence} dict for the whole sequence
        (tube queries) or one dict per frame. Missing IDs default to 1.0.
        """
        T = len(gt_sem)
        if not (len(pred_sem) == len(pred_inst) == len(gt_inst) == T):
            raise ValueError("all inputs need the same number of frames")
        horizons = list(range(T)) if horizons is None else list(horizons)
        valid = [None] * T if valid is None else list(valid)
        if pred_scores is None or isinstance(pred_scores, Mapping):
            scores_t = [pred_scores or {}] * T
        else:
            scores_t = list(pred_scores)
 
        id_map: Dict[int, int] = {}  # GT instance ID -> last matched predicted ID
        seen_gt = set()
        trks = []
        for t in range(T):
            gt = extract_segments(gt_sem[t], gt_inst[t], valid[t], self.things, self.stuff, True, self.num_classes)
            pr = extract_segments(pred_sem[t], pred_inst[t], valid[t], self.things, self.stuff, False, self.num_classes)
            matches, matched_g, matched_p, void_overlap = self._frame(gt, pr, horizons[t], scores_t[t])
            trks.append(self._stq_frame(gt_sem[t], gt_inst[t], pred_sem[t], pred_inst[t], valid[t], horizons[t]))
 
            # VPQ over things, FIERY-style temporal consistency.
            tp_g, tp_p = set(), set()
            for g, p, v in matches:
                if not gt.is_thing[g]:
                    continue
                c = gt.cls[g]
                gid, pid = int(gt.inst[g]), int(pr.inst[p])
                if gid in id_map and id_map[gid] != pid:
                    self.vpq.fn[c] += 1
                    self.vpq.fp[pr.cls[p]] += 1
                    self.id_switches += 1
                else:
                    self.vpq.tp[c] += 1
                    self.vpq.iou[c] += v
                id_map[gid] = pid
                tp_g.add(g)
                tp_p.add(p)
            for g in range(1, len(gt.cls)):
                if gt.is_thing[g]:
                    seen_gt.add(int(gt.inst[g]))
                    if g not in tp_g:
                        self.vpq.fn[gt.cls[g]] += 1
            for p in range(1, len(pr.cls)):
                if not pr.is_thing[p] or p in tp_p or pr.area[p] == 0:
                    continue
                if void_overlap[p] / pr.area[p] > 0.5:
                    continue
                self.vpq.fp[pr.cls[p]] += 1
        self.gt_tracks += len(seen_gt)
        if trks:
            s, n = _association(*(np.concatenate(a) for a in zip(*trks)))
            self.aq_seq[0] += s
            self.aq_seq[1] += n

    def merge(self, other: "PanopticForecastEvaluator") -> None:
        """Add the counts of an evaluator that scored other sequences (e.g. a worker's).

        Merge in sequence order: AP ranks tied scores in the order they were added.
        """
        for h, c in other.pq.items():
            self.pq.setdefault(h, _PQCounter(self.num_classes)).add(c)
        self.vpq.add(other.vpq)
        for h, recs in other.ap_records.items():
            mine = self.ap_records.setdefault(h, {t: [] for t in self.ap_thresholds})
            for t, r in recs.items():
                mine[t].extend(r)
        for h, n in other.ap_ngt.items():
            self.ap_ngt[h] = self.ap_ngt.get(h, 0) + n
        self.id_switches += other.id_switches
        self.gt_tracks += other.gt_tracks
        for h, c in other.conf.items():
            self.conf[h] = self.conf[h] + c if h in self.conf else c.copy()
        for h, (s, n) in other.aq.items():
            acc = self.aq.setdefault(h, [0.0, 0])
            acc[0] += s
            acc[1] += n
        self.aq_seq = [self.aq_seq[0] + other.aq_seq[0], self.aq_seq[1] + other.aq_seq[1]]
 
    # ----------------------------------------------------------------- results
    def compute(self) -> Dict[str, object]:
        per_h = {}
        def order(x):
            return (0, float(x), "") if isinstance(x, (int, float, np.number)) else (1, 0.0, str(x))
 
        for h in sorted(self.pq, key=order):
            c = self.pq[h]
            res = c.summary(self.things + self.stuff)
            th = c.summary(self.things)
            st = c.summary(self.stuff)
            res.update({"PQ_th": th["PQ"], "SQ_th": th["SQ"], "RQ_th": th["RQ"], "PQ_st": st["PQ"]})
            aps = []
            for t in self.ap_thresholds:
                rec = self.ap_records.get(h, {}).get(t, [])
                s = np.asarray([r[0] for r in rec], dtype=np.float64)
                tp = np.asarray([r[1] for r in rec], dtype=np.int64)
                ap = _ap_101(s, tp, self.ap_ngt.get(h, 0))
                res[f"AP@{t:g}"] = ap
                aps.append(ap)
            res["AP"] = float(np.nanmean(aps)) if not all(np.isnan(aps)) else float("nan")
            res["PQ_per_class"] = c.per_class(self.things + self.stuff, self.names)
            if h in self.conf:
                res.update(self._stq(self.conf[h], *self.aq[h]))
            per_h[h] = res
        vpq = self.vpq.summary(self.things)
        stq = self._stq(sum(self.conf.values()), *self.aq_seq) if self.conf else {}
        return {
            **stq,
            "per_horizon": per_h,
            "VPQ": vpq["PQ"],
            "VPQ_SQ": vpq["SQ"],
            "VPQ_RQ": vpq["RQ"],
            "VPQ_per_class": self.vpq.per_class(self.things, self.names),
            "id_switches": int(self.id_switches),
            "id_switch_rate": float(self.id_switches / self.gt_tracks) if self.gt_tracks else 0.0,
        }
 
 
def format_results(res: Dict[str, object]) -> str:
    """Compact text table for logs."""
    nan = float("nan")
    lines = ["horizon     PQ    SQ    RQ  PQ_th PQ_st    AP OccAQ OccSQ"]
    for h, r in res["per_horizon"].items():
        lines.append(
            f"{str(h):>7} {100*r['PQ']:6.1f}{100*r['SQ']:6.1f}{100*r['RQ']:6.1f}"
            f"{100*r['PQ_th']:6.1f}{100*r['PQ_st']:6.1f}{100*r['AP']:6.1f}"
            f"{100*r.get('OccAQ', nan):6.1f}{100*r.get('OccSQ', nan):6.1f}"
        )
    if "OccSTQ" in res:
        lines.append(f"OccSTQ {100*res['OccSTQ']:.1f}   OccAQ {100*res['OccAQ']:.1f}   OccSQ {100*res['OccSQ']:.1f}"
                     "   (whole forecasts, no IoU threshold)")
    lines.append(f"VPQ {100*res['VPQ']:.1f}   ID switches {res['id_switches']} "
                 f"({100*res['id_switch_rate']:.1f}% of GT tracks)")
    return "\n".join(lines)