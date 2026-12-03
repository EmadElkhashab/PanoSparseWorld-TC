#!/usr/bin/env python3
"""Rerun recordings of the main models' panoptic 4D forecasts beside the labels, scene by scene.

One .rrd per val scene. Timeline `sample`: the scene's keyframes (2 Hz). One tab per forecast
horizon (0 / 1 / 2 / 3 s) holds a 3D view per source (the labels, then each model) and the six
current camera images. Voxels are drawn in the current ego frame: each future frame (labels and
forecasts alike are in that frame's own ego frame, as scored) is moved by the ego motion, so the
static scene stays put and the future ego box drives ahead. As in the evaluation, only the voxels
the cameras see (mask_camera of the scored frame) are drawn.

Colours: stuff in muted Occ3D class colours; things by instance. Every label object has its own
colour, and a predicted instance takes the colour of the label object it mostly overlaps over the
forecast (at least 30% of its voxels), so the same object looks the same everywhere; predicted
instances that overlap none are white, thing voxels without an ID dark grey. `classes` (hidden at
first) has the thing voxels in class colours, `ids` a label per instance ("car 17": label object
17, "car ?5": predicted instance 5, which matches none).

Runs in its own environment (rerun-sdk, numpy, pillow), not the training one:
  /home/alkhashe/envs/rerun/bin/python tools/panoptic/vis_rerun.py --scenes scene-0268 --out work_dirs/vis_rerun
  [--models main=work_dirs/s2-mln/preds best=work_dirs/s2-refiner/preds] [--every 2] [--max-samples 10]
View with the same rerun-sdk version: `rerun work_dirs/vis_rerun/scene-0268.rrd` on a machine with a display,
or on the server `rerun --serve-web --web-viewer-port 9090 --port 9876 <files>`, ports 9090 and 9876 forwarded.
"""
from __future__ import annotations

import argparse
import colorsys
import io
import os
import os.path as osp
import pickle

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from PIL import Image

from eval_panoptic import KEYFRAME_DT, frame_targets, load_gt
from panoptic_metrics import FREE_CLASS, OCC3D_CLASSES, THING_CLASSES

FUTURE_FRAMES = (0, 2, 4, 6)
VOXEL, ORIGIN = 0.4, (-40.0, -40.0, -1.0)  # Occ3D-nuScenes grid in the ego frame
CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
CLASS_RGB = np.array([  # Occ3D palette for classes 0-16, as vis_instances.py
    (0, 0, 0), (255, 120, 50), (255, 192, 203), (255, 255, 0), (0, 150, 245), (0, 255, 255),
    (200, 180, 0), (255, 0, 0), (255, 240, 150), (135, 60, 0), (160, 32, 240), (255, 0, 255),
    (139, 137, 137), (75, 0, 75), (150, 240, 80), (230, 230, 250), (0, 175, 0),
], dtype=np.float64)
MUTED_RGB = (0.45 * CLASS_RGB + 0.55 * 200).astype(np.uint8)
UNMATCHED_RGB, VOID_RGB = (255, 255, 255), (60, 60, 60)
EGO_BOX = dict(centers=[(1.0, 0.0, 0.35)], half_sizes=[(2.4, 0.95, 0.8)])  # nuScenes ego car, rear-axle origin
EYE = rrb.EyeControls3D(position=(-32.0, 0.0, 30.0), look_target=(12.0, 0.0, 0.0), eye_up=(0.0, 0.0, 1.0))


def pose(t, r) -> np.ndarray:
    """4x4 transform from a translation and a rotation: a (w, x, y, z) quaternion or a 3x3 matrix."""
    m = np.eye(4)
    r = np.asarray(r, dtype=np.float64)
    if r.shape == (3, 3):
        m[:3, :3] = r
    else:
        w, x, y, z = r
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = t
    return m


def id_rgb(ids: np.ndarray) -> np.ndarray:
    """A strong colour per label object ID (golden-ratio hues), the same in every frame and sample."""
    return np.array([colorsys.hsv_to_rgb((i * 0.618033988749895) % 1.0, 0.85, 0.95) for i in ids]).reshape(-1, 3) * 255


def dense_pred(npz, k: int):
    loc = tuple(npz[f"occ_loc_{k}"].astype(np.int64).T)
    sem = np.full((200, 200, 16), FREE_CLASS, dtype=np.int64)
    inst = np.zeros((200, 200, 16), dtype=np.int64)
    sem[loc] = npz[f"sem_pred_{k}"]
    if f"inst_pred_{k}" in npz.files:
        inst[loc] = npz[f"inst_pred_{k}"]
    return sem, inst


def follow(frames, gts, masks):
    """Predicted ID -> the label object it mostly overlaps over the forecast (>= 30% of its voxels), else None."""
    pairs, sizes = [], {}
    for (ps, pi), (gs, gi), m in zip(frames, gts, masks):
        p = m & (pi > 0) & np.isin(ps, THING_CLASSES)
        for i, n in zip(*np.unique(pi[p], return_counts=True)):
            sizes[int(i)] = sizes.get(int(i), 0) + int(n)
        both = p & (gi > 0) & np.isin(gs, THING_CLASSES)
        pairs.append(np.stack([pi[both], gi[both]], 1))
    out = dict.fromkeys(sizes)
    pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    if len(pairs):
        keys, n = np.unique(pairs, axis=0, return_counts=True)
        for (p, g), c in sorted(zip(keys.tolist(), n.tolist()), key=lambda e: e[1]):
            if c >= 0.3 * sizes[p]:
                out[p] = g  # largest overlap last
    return out


def log_voxels(path: str, sem, inst, mask, gt_of=None) -> None:
    """Stuff, things by instance and by class, and instance labels of one frame under path."""
    occ = mask & (sem != FREE_CLASS)
    idx, s, i = np.argwhere(occ).astype(np.int32), sem[occ], inst[occ]
    th = np.isin(s, THING_CLASSES)
    grid = dict(voxel_size=[VOXEL] * 3, translation=ORIGIN)
    rr.log(f"{path}/stuff", rr.VoxelGridMap(idx[~th], colors=MUTED_RGB[s[~th]], **grid))
    ti, ts = i[th], s[th]
    u, inv = np.unique(ti, return_inverse=True)
    obj_u = u if gt_of is None else np.array([gt_of.get(int(v)) or 0 for v in u], dtype=np.int64)
    col_u = np.where((obj_u > 0)[:, None], id_rgb(obj_u), np.where((u > 0)[:, None], UNMATCHED_RGB, VOID_RGB))
    col = col_u[inv]
    rr.log(f"{path}/instances", rr.VoxelGridMap(idx[th], colors=col.astype(np.uint8), **grid))
    rr.log(f"{path}/classes", rr.VoxelGridMap(idx[th], colors=CLASS_RGB[ts].astype(np.uint8), **grid))
    ids = np.unique(ti[ti > 0])
    centres, labels = [], []
    for v in ids:
        m = ti == v
        centres.append(np.asarray(ORIGIN) + (idx[th][m].mean(0) + 0.5) * VOXEL + (0, 0, 1.0))
        cls = OCC3D_CLASSES[np.bincount(ts[m]).argmax()]
        g = v if gt_of is None else gt_of.get(int(v))
        labels.append(f"{cls} {g}" if g else f"{cls} ?{v}")
    rr.log(f"{path}/ids", rr.Points3D(np.reshape(centres, (-1, 3)), radii=0.1, labels=labels, show_labels=True))


def log_cameras(info: dict, scale: float) -> None:
    for c in CAMS:
        cam = info["cams"][c]
        img = Image.open(cam["data_path"])
        w, h = round(img.width * scale), round(img.height * scale)
        buf = io.BytesIO()
        img.resize((w, h)).save(buf, format="JPEG", quality=85)
        k = np.asarray(cam["cam_intrinsic"], dtype=np.float64).copy()
        k[:2] *= scale
        t = pose(cam["sensor2ego_translation"], cam["sensor2ego_rotation"])
        rr.log(f"cams/{c}", rr.Transform3D(translation=t[:3, 3], mat3x3=t[:3, :3]))
        rr.log(f"cams/{c}", rr.Pinhole(image_from_camera=k, resolution=[w, h], image_plane_distance=2.0))
        rr.log(f"cams/{c}", rr.EncodedImage(contents=buf.getvalue(), media_type="image/jpeg"))


def blueprint(sources) -> rrb.Blueprint:
    tabs = []
    for k, step in enumerate(FUTURE_FRAMES):
        h = f"{step * KEYFRAME_DT:g} s"
        views = [rrb.Spatial3DView(name=f"{title}, {h}", origin="/", eye_controls=EYE,
                                   contents=[f"/h{k}/{name}/**", f"/h{k}/ego/**", "/ego/**"],
                                   overrides={f"/h{k}/{name}/classes": rrb.EntityBehavior(visible=False)})
                 for name, title in sources]
        cams = rrb.Grid(*[rrb.Spatial2DView(name=c, origin=f"/cams/{c}") for c in CAMS], grid_columns=6)
        tabs.append(rrb.Vertical(rrb.Horizontal(*views), cams, row_shares=[3, 1], name=h))
    return rrb.Blueprint(rrb.Tabs(*tabs), rrb.BlueprintPanel(state="collapsed"),
                         rrb.SelectionPanel(state="collapsed"), rrb.TimePanel(state="expanded"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infos", default="data/nuscenes/nuscenes_infos_val_sweep_occ.pkl")
    ap.add_argument("--gt-root", default="data/nuscenes/occ3d_panoptic_tc")
    ap.add_argument("--models", nargs="+", default=["main=work_dirs/s2-mln/preds", "best=work_dirs/s2-refiner/preds"],
                    help="name=pred_dir in eval_panoptic.py's --pred-dir format")
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=1, help="every n-th keyframe")
    ap.add_argument("--max-samples", type=int, default=None, help="per scene")
    ap.add_argument("--image-scale", type=float, default=0.5)
    ap.add_argument("--out", default="work_dirs/vis_rerun")
    args = ap.parse_args()

    with open(args.infos, "rb") as f:
        infos = sorted(pickle.load(f)["infos"], key=lambda e: e["timestamp"])
    models = [m.split("=", 1) for m in args.models]
    sources = [("gt", "labels")] + [(n, n) for n, _ in models]
    os.makedirs(args.out, exist_ok=True)
    for scene in args.scenes:
        idx = [i for i, e in enumerate(infos) if e["scene_name"] == scene][::args.every][:args.max_samples]
        if not idx:
            raise SystemExit(f"{scene} is not in {args.infos}")
        path = osp.join(args.out, f"{scene}.rrd")
        rr.init("panoptic_sw_tc", recording_id=scene)
        rr.save(path, default_blueprint=blueprint(sources))
        rr.send_recording_name(f"{scene}: labels, " + ", ".join(n for n, _ in models))
        rr.log("ego", rr.Boxes3D(**EGO_BOX, colors=[(200, 200, 200)], labels=["ego now"]), static=True)
        for k in range(len(FUTURE_FRAMES)):
            rr.log(f"h{k}/ego", rr.Boxes3D(**EGO_BOX, colors=[(255, 255, 255)], fill_mode="solid"), static=True)
        for n, i in enumerate(idx):
            rr.set_time("sample", sequence=n * args.every)
            info = infos[i]
            log_cameras(info, args.image_scale)
            targets = frame_targets(infos, i, FUTURE_FRAMES)
            cur = pose(info["ego2global_translation"], info["ego2global_rotation"])
            gts = [load_gt(args.gt_root, infos[j]) for _, j in targets]
            masks = [g[2] for g in gts]
            for k, j in targets:
                fut = pose(infos[j]["ego2global_translation"], infos[j]["ego2global_rotation"])
                t = np.linalg.inv(cur) @ fut
                rr.log(f"h{k}", rr.Transform3D(translation=t[:3, 3], mat3x3=t[:3, :3]))
                log_voxels(f"h{k}/gt", gts[k][0], gts[k][1], masks[k])
            for k in range(len(targets), len(FUTURE_FRAMES)):  # past the scene's end
                for name, _ in sources:
                    rr.log(f"h{k}/{name}", rr.Clear(recursive=True))
            for name, pred_dir in models:
                npz = np.load(osp.join(pred_dir, info["token"] + ".npz"))
                frames = [dense_pred(npz, k) for k, _ in targets]
                gt_of = follow(frames, [(g[0], g[1]) for g in gts], masks)
                for (k, _), (sem, inst) in zip(targets, frames):
                    log_voxels(f"h{k}/{name}", sem, inst, masks[k], gt_of)
        rr.disconnect()
        print(f"{path}: {len(idx)} samples, {os.path.getsize(path) / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
