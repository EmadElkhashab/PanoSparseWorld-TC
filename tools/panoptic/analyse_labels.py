"""Panoptic nuScenes point labels and nuScenes boxes vs. Occ3D voxels. Prints a summary only.

Usage: python tools/panoptic/analyse_labels.py <nusc_root> <gts_root> <num_val_scenes>
"""
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils import splits
from pyquaternion import Quaternion

ROOT, GTS, NUM_SCENES = sys.argv[1], sys.argv[2], int(sys.argv[3])
PC_MIN, VS = np.array([-40., -40., -1.]), 0.4
GRID = np.array([200, 200, 16])
MARGINS = [0.0, 0.2, 0.4, 0.8]
ASSIGN_MARGIN = 0.2

# nuScenes general category -> Occ3D index (lidarseg 16-class mapping; 0 = others)
GEN2OCC = {
    'movable_object.barrier': 1, 'vehicle.bicycle': 2, 'vehicle.bus.bendy': 3,
    'vehicle.bus.rigid': 3, 'vehicle.car': 4, 'vehicle.construction': 5,
    'vehicle.motorcycle': 6, 'human.pedestrian.adult': 7, 'human.pedestrian.child': 7,
    'human.pedestrian.construction_worker': 7, 'human.pedestrian.police_officer': 7,
    'movable_object.trafficcone': 8, 'vehicle.trailer': 9, 'vehicle.truck': 10,
    'flat.driveable_surface': 11, 'flat.other': 12, 'flat.sidewalk': 13,
    'flat.terrain': 14, 'static.manmade': 15, 'static.vegetation': 16}


def pct(a, b):
    return f'{100.0 * a / max(b, 1):.1f}%'


def in_boxes(p, C, R, H, margin):
    """p [N,3], boxes C [B,3], R [B,3,3] (box->ego), H [B,3] half sizes -> [N,B] bool, local coords."""
    local = np.einsum('nbk,bkj->nbj', p[:, None, :] - C[None], R)
    return (np.abs(local) <= H[None] + margin).all(-1)


t0 = time.time()
nusc = NuScenes('v1.0-trainval', ROOT, verbose=False)
pidx2occ = np.zeros(32, np.int64)
for c in nusc.category:
    pidx2occ[c['index']] = GEN2OCC.get(c['name'], 0)

# instance rank within its scene (instance.json order), to test how panoptic IDs are assigned
scene_insts = defaultdict(list)
for inst in nusc.instance:
    sc = nusc.get('sample', nusc.get('sample_annotation', inst['first_annotation_token'])['sample_token'])['scene_token']
    scene_insts[sc].append(inst['token'])
rank_all = {t: i + 1 for toks in scene_insts.values() for i, t in enumerate(toks)}

val = sorted((s for s in nusc.scene if s['name'] in set(splits.val)), key=lambda s: s['name'])
scenes = val[::max(len(val) // NUM_SCENES, 1)][:NUM_SCENES]

S = Counter()
inst_per_frame, inst_per_frame_cam, box_fill = [], [], []
tok2pids, pid2toks = defaultdict(Counter), defaultdict(set)
rank_hits = rank_total = 0
max_pid_per_scene = []

for scene in scenes:
    s_tok2pid = defaultdict(Counter)
    voxel_pairs = []  # (pid, box token) for voxels labelled by both
    token = scene['first_sample_token']
    scene_max_pid = 0
    while token:
        sample = nusc.get('sample', token)
        token = sample['next']
        sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        S['frames'] += 1

        # LiDAR points + panoptic labels, in ego frame
        pts = np.fromfile(os.path.join(ROOT, sd['filename']), dtype=np.float32).reshape(-1, 5)[:, :3]
        pano = np.load(os.path.join(ROOT, f'panoptic/v1.0-trainval/{sd["token"]}_panoptic.npz'))['data']
        if len(pano) != len(pts):
            S['len_mismatch'] += 1
            continue
        pts = pts @ Quaternion(cs['rotation']).rotation_matrix.T + np.array(cs['translation'])
        pcat, pid = pano // 1000, pano % 1000
        pocc = pidx2occ[pcat]
        pthing = (pocc >= 1) & (pocc <= 10)
        S['thing_pts'] += pthing.sum()
        S['thing_pts_id0'] += (pthing & (pid == 0)).sum()
        S['stuff_pts_idnot0'] += (~pthing & (pid != 0) & (pcat != 0)).sum()
        scene_max_pid = max(scene_max_pid, int(pid.max()))

        # boxes in ego frame
        C, R, H, K, T = [], [], [], [], []
        for ann_tok in sample['anns']:
            ann = nusc.get('sample_annotation', ann_tok)
            k = GEN2OCC.get(ann['category_name'], 0)
            if not 1 <= k <= 10:
                continue
            box = nusc.get_box(ann_tok)
            box.translate(-np.array(ep['translation']))
            box.rotate(Quaternion(ep['rotation']).inverse)
            C.append(box.center); R.append(box.rotation_matrix)
            H.append(np.array([box.wlh[1], box.wlh[0], box.wlh[2]]) / 2)
            K.append(k); T.append(ann['instance_token'])
        C, R, H, K = map(np.array, (C, R, H, K))
        B = len(T)

        # majority panoptic ID of the points inside each box -> token<->ID mapping
        tp, tid = pts[pthing & (pid > 0)], pid[pthing & (pid > 0)]
        if B and len(tp):
            inside = in_boxes(tp, C, R, H, 0.0)
            for b in range(B):
                ids = tid[inside[:, b]]
                if len(ids) >= 3:
                    maj = Counter(ids.tolist()).most_common(1)[0][0]
                    s_tok2pid[T[b]][maj] += 1
                    rank_total += 1
                    rank_hits += int(maj == rank_all[T[b]])

        # Occ3D thing voxels
        occ = np.load(os.path.join(GTS, scene['name'], sample['token'], 'labels.npz'))
        sem, cam = occ['semantics'], occ['mask_camera'].astype(bool)
        thing = (sem >= 1) & (sem <= 10)
        vidx = np.argwhere(thing)
        vcls = sem[thing]
        vcam = cam[thing]
        centers = PC_MIN + (vidx + 0.5) * VS
        n, ncam = len(vidx), vcam.sum()
        S['thing_vox'] += n
        S['thing_vox_cam'] += ncam
        S['others_vox'] += (sem == 0).sum()

        # coverage by panoptic points (same class, ID > 0)
        pv = np.floor((tp - PC_MIN) / VS).astype(np.int64)
        ok = ((pv >= 0) & (pv < GRID)).all(1)
        pgrid = np.zeros(GRID, np.int32)
        pgrid[tuple(pv[ok].T)] = tid[ok]
        pcls_grid = np.zeros(GRID, np.int64)
        pcls_grid[tuple(pv[ok].T)] = pocc[pthing & (pid > 0)][ok]
        has_pt = (pgrid[thing] > 0) & (pcls_grid[thing] == vcls)
        S['vox_with_pt'] += has_pt.sum()
        S['vox_with_pt_cam'] += (has_pt & vcam).sum()

        if B == 0 or n == 0:
            S['vox_no_box_frames'] += int(n > 0)
            inst_per_frame.append(0); inst_per_frame_cam.append(0)
            continue

        same = vcls[:, None] == K[None]
        for m in MARGINS:
            hit = (in_boxes(centers, C, R, H, m) & same).any(1)
            S[f'cov_{m}'] += hit.sum()
            S[f'cov_cam_{m}'] += (hit & vcam).sum()
        ins = in_boxes(centers, C, R, H, ASSIGN_MARGIN) & same
        S['multi_box'] += (ins.sum(1) > 1).sum()
        any_cls = in_boxes(centers, C, R, H, 0.0).any(1)
        S['other_cls_box_only'] += (any_cls & ~ins.any(1)).sum()

        # assignment: nearest same-class box centre among containing boxes
        d = np.linalg.norm(centers[:, None] - C[None], axis=-1)
        d[~ins] = np.inf
        owner = np.where(ins.any(1), d.argmin(1), -1)
        inst_per_frame.append(len(set(owner[owner >= 0].tolist())))
        inst_per_frame_cam.append(len(set(owner[(owner >= 0) & vcam].tolist())))
        for v in np.nonzero(has_pt & (owner >= 0))[0]:
            voxel_pairs.append((int(pgrid[tuple(vidx[v])]), T[owner[v]]))

        # box fill: same-class voxels inside the box / box volume in voxels
        in0 = in_boxes(centers, C, R, H, 0.0) & same
        for b in range(B):
            if in0[:, b].any():
                box_fill.append(in0[:, b].sum() / (8 * H[b].prod() / VS ** 3))

    max_pid_per_scene.append(scene_max_pid)
    # scene-level consistency
    s_pid2tok = defaultdict(set)
    for tok, cnt in s_tok2pid.items():
        S['tokens'] += 1
        S['tokens_one_id'] += int(len(cnt) == 1)
        for p in cnt:
            s_pid2tok[p].add(tok)
    S['ids'] += len(s_pid2tok)
    S['ids_one_token'] += sum(len(v) == 1 for v in s_pid2tok.values())
    tok_major = {t: c.most_common(1)[0][0] for t, c in s_tok2pid.items()}
    for p, t in voxel_pairs:
        if t in tok_major:
            S['vox_pairs'] += 1
            S['vox_agree'] += int(tok_major[t] == p)

ipf, ipfc = np.array(inst_per_frame), np.array(inst_per_frame_cam)
fill = np.array(box_fill)
print(f'analysed {len(scenes)} val scenes, {S["frames"]} frames in {time.time() - t0:.0f}s; '
      f'point/label length mismatches: {S["len_mismatch"]}')
print('-- panoptic labels')
print(f'  thing points with instance ID 0: {pct(S["thing_pts_id0"], S["thing_pts"])}; '
      f'stuff points with ID != 0: {S["stuff_pts_idnot0"]}')
print(f'  max instance ID per scene: median {int(np.median(max_pid_per_scene))}, max {max(max_pid_per_scene)}')
print(f'  instance tokens keeping ONE panoptic ID over the scene: {pct(S["tokens_one_id"], S["tokens"])} '
      f'of {S["tokens"]}; panoptic IDs mapping to ONE token: {pct(S["ids_one_token"], S["ids"])} of {S["ids"]}')
print(f'  panoptic ID == rank of instance in instance.json within scene: {pct(rank_hits, rank_total)}')
print('-- Occ3D thing voxels (classes 1-10)')
print(f'  per frame: {S["thing_vox"] / S["frames"]:.0f} (camera-visible {S["thing_vox_cam"] / S["frames"]:.0f}); '
      f'"others" voxels per frame {S["others_vox"] / S["frames"]:.0f}')
print(f'  containing >=1 same-class panoptic point: {pct(S["vox_with_pt"], S["thing_vox"])} '
      f'(camera-visible {pct(S["vox_with_pt_cam"], S["thing_vox_cam"])})')
for m in MARGINS:
    print(f'  inside a same-class box, margin {m} m: {pct(S[f"cov_{m}"], S["thing_vox"])} '
          f'(camera-visible {pct(S[f"cov_cam_{m}"], S["thing_vox_cam"])})')
print(f'  in >1 same-class box (margin {ASSIGN_MARGIN}): {pct(S["multi_box"], S["thing_vox"])}; '
      f'only inside a box of another class: {pct(S["other_cls_box_only"], S["thing_vox"])}')
print(f'  box ID vs panoptic-point ID agree on {pct(S["vox_agree"], S["vox_pairs"])} of {S["vox_pairs"]} voxels with both')
print('-- boxes / instances')
print(f'  box fill (same-class voxels / box volume): median {np.median(fill):.1%}, mean {fill.mean():.1%}, n={len(fill)}')
print(f'  instances with >=1 voxel per frame: mean {ipf.mean():.1f}, p99 {np.percentile(ipf, 99):.0f}, max {ipf.max()}; '
      f'camera-visible: mean {ipfc.mean():.1f}, p99 {np.percentile(ipfc, 99):.0f}, max {ipfc.max()}')
