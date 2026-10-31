# Panoptic SparseWorld-TC: implementation plan

Status 14 Oct 2026 (first written 11 Oct). This file builds on the integration plan from 10 Oct (claude.ai doc "Panoptic SparseWorld-TC — Integration Plan"). It records what that plan has to change after checking this repo and the data on `hpcgpu11`, then lists the work packages, files and experiments.

## Progress

| Item | State (rows dated) |
|---|---|
| Gates | Gate 1 (due 6 Nov) met 11 Oct; Gate 2 (due 18 Dec) met 13 Oct; Gate 3, the experiment freeze, on 5 Feb; final version 12 Mar |
| E0 baseline | 25.40 mIoU / 48.69 IoU over 1–3 s (paper: 25.60 / 49.02); predictions in `work_dirs/e0/preds` |
| Labels, metrics, L0 (WP1, WP2) | Done 11 Oct: all 34,149 keyframes, no void; GT scored against GT gives 1.0 on every metric |
| Baselines B1–B3 (WP3) | Done 11 Oct: B2 (non-oracle) VPQ 4.8; B3 oracle 13.3; B1 oracle 55.1 |
| Tube head, S1, S2 (WP4) | Done 13 Oct: S2 beats B2 at every horizon, VPQ 6.3 against 4.8 (section 4) |
| S3, joint fine-tuning | Done 15 Oct (`work_dirs/s3-feat/`, features-only gradient at R2's rates): forecast intact (mean mIoU 1–3 s 25.53 against S2's 25.46); AP +1.1 to +1.5 at every horizon, object PQ +0.1 to +0.2, VPQ 6.4 against 6.3 (section 4). Not yet separated from 6 more epochs of branch training (section 5, item 8) |
| Recipe tests R1–R4 | Done 14 Oct: the collapse came from the branch's gradient into the trunk's points and semantic scores (section 4) |
| Anchors as queries (WP5) | Closed 18 Oct: every variant stays below the tube head (best: the frozen hybrid, VPQ 4.7 against S1's 4.9); with the trunk trained the forecast drifts (section 4) |
| RQ3 analysis | `tools/panoptic/dynamic_iou.py` (14 Oct): dynamic-class IoU and moving / static recall per horizon |
| Waymo (E2) | Parked 14 Oct |
| Best model (idea 2, voxel refiner) | 30 Oct: the all-data refiner on S2 + MLN, **VPQ 10.2** on full val (object PQ 13.6 / 7.1 at 0 / 3 s, stuff PQ 38.3, mIoU 36.6 / 27.6); `configs/panoptic/sw-tc-pano-s2-refiner.py`, `work_dirs/s2-refiner/epoch_6.pth`. Refiner variants r2-r6 (25%) stay at 9.5-9.6 |
| Trunk geometry probe (g1) | Done 30 Oct, negative: the trunk's Chamfer weighting small classes makes about 3 points more of them coverable with the trunk intact, but VPQ moves 10.15 → 10.23 under the best model's refiner |
| Second stage on the segments | Done 30 Oct, negative: perfect trimming of the best model's segments would reach VPQ 23.95 and perfect rejection 14.25, but learned rejection and trimming from the prediction alone stay at 10.2-10.3 (section on the second stage) |
| Train vs val | 30-31 Oct: the best model scores VPQ 37.0 / 35.6 on train scenes against 10.2 on val; the trunk's own mIoU at 0 s is 52.8 on train against 27.0 (300 samples), so the heads and the refiner train on much cleaner forecasts than they meet at test time |
| Depth-aware refiner (r6) | Done 31 Oct, negative: VPQ 9.6 on full val at 25%, as r5 (9.5) and the image-free r1 (9.5); feeding it exact depths instead of its own adds 0.2 (600 samples) |
| Next | 31 Oct: open after r6. The untested lead is the train-vs-val gap: training the refiner on val-like (degraded) trunk outputs. The earlier "Next" (m2f, 19 Oct) closed at 5.3 |

## 1. Changes to the integration plan

| Topic | Integration plan says | Code and data show | Change |
|---|---|---|---|
| Checkpoint | Not verified; a 70-epoch run as fallback | `sw-tc-small.pth` is released (Hugging Face) and sits in `configs/` | Gate 1 becomes an evaluation run. Drop the 70-epoch run and the cluster-time request unless E0 misses by more than 1 point |
| Forecast frames | T = 6 future frames, 7 frames over 0–3 s, random horizon L | `future_frames = [0, 2, 4, 6]` for train and test: 4 frames at 0, 1, 2, 3 s. The random horizon is only used when `future_frames=None` | Tubes span 4 frames. Metrics stay at 0/1/2/3 s |
| Anchors | Start from random points in every frame; fix the evaluation seed | `init_points` is a learned embedding shared by all frames, so inference is deterministic | Drop the seed risk. Use 3 training seeds for the final table only if time allows |
| Trajectory conditioning | One trajectory token per frame that instance queries can attend to | No tokens: `fut2cur` (4×4, flattened) modulates the anchor features through `pe_mln`, and a time embedding is added | The instance branch either relies on the anchor features, which already carry the condition, or applies the same MLN to per-frame query embeddings (A5) |
| Future-frame labels | Transform into the forecast frame | Each future frame is supervised in its own ego frame; `fut2cur` only conditions the model | Drop label step 4. IDs need no transform |
| Box margin | 0.8 m (SparseOcc); the day plan says 0.2 m | 0.2 m per side covers 99.5% of thing voxels, 0.4 m per side 100% (section 2) | Pass 1: inside the box, nearest centre on overlaps (75% of thing voxels). Pass 2: same-class boxes grown by 0.8 m in total, 0.4 m per side, as in SparseOcc (the rest). Anything left is void |
| Box fill risk | LighTROcc measured 17.6% on nuScenes-Occupancy | Occ3D median is 56% | Downgrade the risk. No bbox-aware second protocol unless it turns out to be needed |
| Query count | M = 200, check against p99 | p99 is 93 and the max 102 instances per frame (val sample) | Keep 200 queries. The M = 100 setting in A6 is below the max |
| Notation | M means both points per anchor (128) and instance queries (200) | | Write P = 128 points per anchor and K = 200 instance queries |
| Panoptic nuScenes | Not used | Point labels for all 34,149 keyframes, IDs stable within a scene | Use them to validate generated voxel IDs (99.7% agreement), not as voxel ground truth |
| Instance-branch input | "Reads the final anchor features" | The transformer returns only class scores and points | Add a flag that also returns the final `query_feat` [B·4, 600, 256] |
| Hardware | 4 GPUs, batch 2 per GPU, bf16 | `hpcgpu11`: 4× RTX 2080 Ti 11 GB. `hpcgpu10`: 3× TITAN RTX 24 GB. Both shared, no scheduler, no bf16 | Run stages 1–2 with a frozen trunk at batch 1 in fp16, optionally from cached trunk outputs. Measure whether stage 3, A2 and A7 fit in 24 GB on `hpcgpu10` before asking for other hardware (open decision 1) |
| Model design | Option B: tube queries in a separate decoder that reads the anchors | Built (WP4). With the trunk frozen, S1 trails B2 because its masks are imprecise | Add the option the integration plan lacks: the trunk's own anchors as tube queries, trained jointly (WP5), with extra object anchors as a fallback (WP5b). E1 compares them with the tube head |
| Code from the 10 Oct session | `panoptic_metrics.py` and `gen_panoptic_occ3d.py` "in the chat" | Now in `tools/panoptic/` with their tests | Checked against the data and extended (WP1, WP2). The metrics stay in `tools/panoptic/`: `models/metrics/__init__.py` compiles the Chamfer and EMD CUDA extensions on import, and the metrics must run with numpy alone |
| Training script | | `train.py` writes to `/lpai/output/...`, the authors' cluster | Add `--work-dir`, defaulting to `work_dirs/<config>` |

## 2. Are the panoptic labels on disk sufficient?

Inputs checked:
- Occ3D `gts/` (semantics only)
- nuScenes boxes with `instance_token`
- Panoptic nuScenes, in `/home/datasets/nuscenes/panoptic`

Sample: 20 val scenes, 803 keyframes. Script: `tools/panoptic/analyse_labels.py`.

### Panoptic nuScenes format
- One file per LiDAR keyframe: `panoptic/v1.0-trainval/<LIDAR_TOP sample_data token>_panoptic.npz`.
- Key `data`, uint16, one value per point of the matching `.pcd.bin`.
- Value = `category_index * 1000 + instance_id`.
  - `category_index` follows `v1.0-trainval/category.json`, which has 32 general classes.
  - `instance_id` is 0 for stuff.
- `panoptic.json` maps sample_data tokens to files.

### Results

| Check | Result |
|---|---|
| Point count matches the LiDAR file | 803 / 803 frames |
| Instance token keeps one panoptic ID over its scene | 99.3% of 1,195 |
| Panoptic ID maps to one instance token | 99.2% |
| Panoptic ID equals the instance's rank in `instance.json` | 5.7%, so IDs have to be matched geometrically |
| Occ3D thing voxels that contain a same-class labelled point | 14.5% (23.7% of camera-visible ones) |
| Occ3D thing voxels inside a same-class box, at margin 0 / 0.2 / 0.4 / 0.8 m | 75.2% / 99.5% / 100% / 100% |
| Voxels inside more than one same-class box (0.2 m) | 0.7% |
| Box ID vs. panoptic point ID, on voxels that have both | 99.7% agree (313k voxels) |
| Box fill: same-class voxels / box volume | median 56%, mean 61% |
| Instances with at least one voxel per frame | mean 27, p99 93, max 102 (camera-visible: 23 / 77 / 85) |

### Conclusion
- **Everything needed is already on disk; nothing has to be downloaded.**
- **Panoptic nuScenes alone is not enough.** Its points come from one LiDAR sweep and reach only 15% of Occ3D's thing voxels, which were densified from many sweeps.
- **Box-based IDs are the voxel ground truth.** They come from `sample_annotation.instance_token`, cover 99.5% of thing voxels at 0.2 m, and agree with the panoptic points on 99.7% of voxels. Panoptic nuScenes is the independent check.
- **Thing classes are Occ3D 1–10.** These include barrier and traffic cone, as in Panoptic nuScenes. Class 0 ("others", e.g. emergency vehicles and debris) gets no ID.
- **The full run confirms it.** Over all 34,149 keyframes: void 0.00%, fallback pass 23.7%, box fill 58.9%, instances per frame mean 24.8, p99 92, max 128 (so K = 200 queries still covers the busiest frame).
- **Coordinate frame.** Labels are in the ego frame at the LIDAR_TOP timestamp. The loader takes `fut2cur` from the CAM_FRONT ego pose, a few tens of ms apart, which makes no practical difference.

## 3. Work packages

**Input rule (11 Oct):** the model sees only the multi-view camera images and the planned ego trajectory. LiDAR data — points, lidarseg, Panoptic nuScenes, LiDAR detections — never enters the model; it may only serve label generation and offline checks.

Run everything from the repo root in the `sparseworld` env. The CPU-only packages (WP1, WP2) can start now; the GPU ones wait for a free card (open decision 1).

### WP0 Baseline reproduction (Gate 1), 1 GPU
1. `train.py`: add `--work-dir` in place of the hard-coded `/lpai/...` path.
2. `val.py`: add `--save-preds DIR`, which writes each sample's 4 frames as `<token>.npz` in the `--pred-dir` format of `tools/panoptic/eval_panoptic.py` (a few GB for val). B2, B3 and debugging reuse these files.
3. Run E0 (section 4). Log time per sample and peak memory; these drive every later compute estimate.

**Done when:** average mIoU and IoU over 1–3 s are within 1 point of 25.60 and 49.02.

**Status:** done (11 Oct). E0 passed on `hpcgpu10` and the rerun with `--save-preds` reproduced it exactly; predictions are in `work_dirs/e0/preds` (618 MB), the log in `work_dirs/e0/val.log`. Inference takes 5 min on one TITAN RTX (5.4 GB); the existing mIoU loops take most of the 34 min.

| Horizon | mIoU | IoU | Samples |
|---|---|---|---|
| 0 s | 31.25 | 51.44 | 6,019 |
| 1 s | 27.81 | 50.24 | 5,719 |
| 2 s | 25.31 | 48.82 | 5,419 |
| 3 s | 23.09 | 47.01 | 5,119 |
| 1–3 s average | 25.40 | 48.69 | paper: 25.60 / 49.02 |

### WP1 Panoptic labels, CPU (done 11 Oct)
Run: `python tools/panoptic/gen_panoptic_occ3d.py --workers 16` (6.4 min for all keyframes).

| File | Purpose |
|---|---|
| `tools/panoptic/gen_panoptic_occ3d.py` | Writes `data/nuscenes/occ3d_panoptic_tc/<scene>/<token>/labels.npz`: Occ3D's `semantics`, `mask_lidar` and `mask_camera`, plus `instances` (uint16 [200,200,16]; 0 = none, and a thing voxel with 0 is void). Also `<scene>/id_map.json` (instance_token → ID) and `stats.jsonl`. Pass 1: inside a same-class box, nearest centre on overlaps. Pass 2: boxes grown by 0.8 m in total. IDs run 1..N per scene and stay stable across frames |
| `tools/panoptic/test_gen_panoptic_occ3d.py` | Synthetic boxes: in-box assignment, rotation, margin, overlap, other-class boxes, fallback, stable IDs, box fill; `main()` on a fake two-keyframe scene |
| `tools/panoptic/analyse_labels.py` | The section 2 analysis, including agreement with Panoptic nuScenes |
| `tools/panoptic/vis_instances.py` | ID-coloured bird's-eye views (±25 m around the ego car) of 20 random val sequences × 4 frames, in `work_dirs/labels/vis/` |

**Done when:**
- the tests pass ✓
- void share is below 1% (0.00% ✓) and agreement with Panoptic nuScenes is at least 99% (99.7% on 20 val scenes ✓)
- GT scored against GT gives PQ = VPQ = 1.0 (L0 ✓)
- the renders look right ✓ (IDs hold across frames for parked and moving vehicles, pedestrians and barriers; objects entering the view get new IDs)

### WP2 Metrics, CPU (done 11 Oct)
Tests: `pytest -q tools/panoptic` (29 tests, 2 s, numpy only).

| File | Purpose |
|---|---|
| `tools/panoptic/panoptic_metrics.py` | `PanopticForecastEvaluator`. **PQ/SQ/RQ** per class and horizon: IoU > 0.5, void ignored, and predictions that are mostly void not counted as false positives. **VPQ** over each sequence (FIERY: an ID switch counts as one FP plus one FN). **AP** at IoU 0.1/0.2/0.3, class-agnostic by default (LighTROcc). **ID switches** |
| `tools/panoptic/eval_panoptic.py` | Builds each sample's sequence with `eval_miou`'s scene-end rule, loads the labels with `mask_camera` and runs the evaluator. Used from the command line (`--gt-as-pred` or `--pred-dir`) and by the dataset. Defines the prediction file format the baselines write |
| `tools/panoptic/test_panoptic_metrics.py`, `test_eval_panoptic.py` | GT vs. GT = 1.0; a one-voxel shift lowers SQ, not RQ; an ID swap lowers VPQ, not PQ; void, valid mask, AP ranking, class-agnostic AP; the scene-end rule; sparse-to-dense predictions |
| `loaders/nuscenes_occ_dataset.py` | `eval_panoptic()` on the model's results |
| `val.py` | `--panoptic` runs `eval_panoptic()` after mIoU |

**Done when:** the tests pass ✓ and GT fed in as the prediction scores 1.0 on val (L0 ✓). GT fed through `val.py`'s result layout already scores 1.0 on 60 val samples; semantics without IDs scores 0 on things and 1.0 on stuff.

### WP3 Baselines, CPU, after WP0–WP2
`tools/panoptic/baselines.py` has one subcommand per baseline and writes `work_dirs/baselines/<id>/metrics.json`.
- **B1 copy-last:** the 0 s panoptic labels, moved into each future ego frame by ego motion (the LIDAR_TOP ego poses in the info files) and held static. GT input is the oracle; stage-1 output is the non-oracle version. Oracle done: `python tools/panoptic/baselines.py b1 --workers 16` (3 min), results below.
- **B2 semantics + components:** E0 predictions, 3D connected components per thing class (26-neighbourhood), with IDs carried from frame to frame by greedy IoU ≥ 0.1 after compensating ego motion; score = component size. Done: `python tools/panoptic/baselines.py b2 --workers 16` (5 min).
- **B3 constant-velocity boxes:** E0 semantics, where thing voxels take the ID of a box moved at constant velocity, by the label generator's assignment rule. The oracle uses GT boxes and velocities (devkit `box_velocity`). Oracle done: `python tools/panoptic/baselines.py b3 --workers 16` (4 min). The only predicted boxes on disk (`/home/datasets/nuscenes/detections/results_val.json`) come from a LiDAR detector, so they count as a reference, not a camera baseline.
- **B4 and B5** need the trained branch (section 4).

B1 oracle on val (11 Oct). A perfect 0 s scene held static keeps about half its panoptic quality after 1 s; pedestrians lose most:

| Horizon | PQ | PQ things | PQ stuff | AP | Car PQ | Pedestrian PQ |
|---|---|---|---|---|---|---|
| 0 s | 100 | 100 | 100 | 100 | 100 | 100 |
| 1 s | 52.0 | 44.9 | 63.8 | 50.9 | 44.1 | 17.5 |
| 2 s | 42.8 | 36.3 | 53.7 | 41.3 | 35.7 | 12.7 |
| 3 s | 36.1 | 31.0 | 44.5 | 33.5 | 30.3 | 10.0 |

VPQ 55.1 over the sequences, with 635 ID switches (0.4% of GT tracks): copied IDs still switch when a car moves onto the spot where another car stood.

All three baselines on val (11 Oct). Thing PQ is the score the tube model has to raise; B2 is the only non-oracle baseline so far, so the Gate 2 bar is VPQ 4.8:

| Baseline | Input | PQ things 0 / 1 / 2 / 3 s | AP at 1 s | VPQ | ID switches |
|---|---|---|---|---|---|
| B1 copy-last | GT 0 s labels (oracle) | 100 / 44.9 / 36.3 / 31.0 | 50.9 | 55.1 | 0.4% |
| B2 semantics + components | E0 forecast | 7.1 / 5.0 / 3.9 / 3.1 | 14.2 | 4.8 | 0.7% |
| B3 constant-velocity boxes | GT boxes (oracle) + E0 forecast | 17.6 / 13.9 / 11.3 / 9.1 | 30.5 | 13.3 | 0.0% |

- **The forecast's thing voxels are the bottleneck, not the IDs.** Even with true boxes (B3), thing PQ stays below 18; car PQ falls from 32.5 at 0 s to 16.4 at 3 s.
- **Pedestrians are out of reach at IoU > 0.5.** Pedestrian PQ is at most 6.4 for B2 and B3, which supports reporting AP at IoU 0.1–0.3.
- **Stuff PQ is the same for B2 and B3** (26.1 / 25.2 / 24.0 / 22.2), since both take stuff from E0.

### WP4 Model (code done 11 Oct)
Written from scratch; there is no existing Mask2Former port. Tests: `pytest -q tests/test_panoptic_head.py` (5 tests, CPU). A GPU smoke test on real samples with the S2 config showed:
- **Weights.** The released weights load with only the branch's 137 parameters missing.
- **Size.** 10.1M trainable parameters, all in the branch.
- **Cost.** A training step on a 4-frame sample takes 0.42 s and 2.2 GB with the frozen trunk.
- **Output.** A test step returns IDs and scores for all 4 frames.

| File | What it does |
|---|---|
| `models/sparse_world_transformer.py`, `models/sparse_world_head.py` | `decoder.return_query_feats` (off by default) also returns the final-layer anchor features `query_feat` [B·T, 600, 256]; the baseline and strict checkpoint loading are unchanged |
| `models/panoptic/tube_head.py` | `TubeQueryHead`:<br>• 200 queries; 6 layers of masked cross-attention over the anchors of all frames (sine encoding of anchor centres + time encoding), self-attention, FFN<br>• attention masks from anchor embeddings, with the empty-mask guard<br>• one class per query (10 things + no-object), shared over time<br>• per query and frame (query + time encoding): a mask embedding, a centre and a per-axis size, so a query can follow its object<br>• point embeddings: MLP(anchor feature ⊕ sine encoding of the point ⊕ the trunk's 17 class scores)<br>• mask logit = dot product − ½‖(x − centre) / size‖². Without the Gaussian term, a first overfit run on 29 samples stalled at dice 0.25: shared point embeddings cannot single out one of ~25 objects<br>• deep supervision on all 7 stages<br>• inference: Mask2Former panoptic assignment over the tube (score × mask probability, overlap filter 0.8); voxel ID = the most frequent ID among its points; padding voxels take a neighbour's ID. `merge='query'` (default) lets a confident query set the class of the voxels it claims; `merge='semantic'` gives IDs only to the semantic head's thing voxels |
| `models/panoptic/targets.py` | Each predicted point takes the instance ID of its nearest occupied GT voxel (mmcv kNN on the GPU); points more than 0.6 m from every voxel are ignored. Also gives each instance's voxel centroid per frame |
| `models/panoptic/matcher.py` | Hungarian matching per sample on 2·CE + 5·BCE + 5·Dice + 5·centre L1, masks at shared points over the whole tube |
| `models/panoptic/losses.py` | CE (no-object 0.1), BCE and Dice at importance-sampled points (12,544 per tube, 3× oversampling, 75% most uncertain), and 5·L1 between each matched query's centre and its instance's voxel centroid per frame; `loss_ramp_iters` ramps the branch in (S3) |
| `models/sparse_world_panoptic.py` | `SparseWorldPanoptic(SparseWorld)`: freezes the trunk (S1, S2) or only the backbone (S3, which adds the semantic loss); at test time adds `inst_pred` and `inst_scores` to every frame's output |
| `loaders/pipelines/loading.py` | `LoadOccFromFile(with_instances=True)` reads `instances` (as int32) from the panoptic labels into `voxel_instances` |
| `configs/panoptic/sw-tc-pano-s{1,2,3}.py` | **S1:** tubes over frames 0/1/2/3 s, trunk frozen, 25% subset (every 4th sample), 6 epochs, AdamW 1e-4, gradient clip 0.1, starts from `configs/sw-tc-small.pth`.<br>**S2:** S1 on all samples, 12 epochs.<br>**S3:** forecaster and image neck at 2e-6 (recipe R2; the first attempt at 2e-5 and 1e-4 collapsed), backbone frozen, branch at 1e-4, instance loss ramped in over 9,000 iterations.<br>S2 and S3 start from the previous stage via `--override load_from=...` |
| `tools/panoptic/cache_trunk.py` (optional) | Not written: with the frozen trunk a step is already cheap (0.42 s, 2.2 GB), so caching only pays if data loading turns out to be the bottleneck |
| `tests/test_panoptic_head.py` | Targets, matcher, finite losses with gradients, empty-mask guard, and an overfit check: on a toy scene the loss falls more than 4× and inference keeps one ID per object across frames |

Not yet in the branch: trajectory conditioning of the queries (A5's MLN variant); the anchors already carry the trajectory through the trunk.

Findings while building WP4 (12 Oct):
- **No current-frame-only stage.** The trunk must run with the frame set it was trained on ([0, 2, 4, 6]). With `future_frames = [0]` alone, its 0 s stuff PQ falls from 26.8 to 15.5 (21 val samples), so S1 now trains tubes over all 4 frames on a 25% subset.
- **Subsets used to get the wrong history (fixed).** `collect_cam_sweeps` took each sample's previous keyframe from the neighbouring entry of the dataset list. With `load_interval` that entry was 4 or 1,000 samples back, often in another scene. It now walks the `prev` tokens through the full split; on the full val set the history is identical to before (2,007 of 2,007 checked), so E0 and the baselines are unaffected.
- **Test mode needs consecutive samples.** In a single process, test mode loads only the current frame's images and reuses cached features of earlier samples, which is valid only for `val.py` over the full set in order. Evaluations of spaced samples need `force_offline=True` on `LoadMultiViewImageFromMultiSweeps`.
- **Disk reads retry (16 Oct).** The images sit on NFS (`data/nuscenes/samples` links to `/home/datasets`). A file that vanished for a moment crashed the full-data hybrid in epoch 3 and a watchdog check. `loaders/robust_io.py` wraps mmcv's disk read with retries (waits of 2 to 32 s, about a minute in all), so every loader survives such hiccups (`tests/test_robust_io.py`).
- **`val.py` is reproducible in its metrics, not in every voxel.** It turns on `cudnn.benchmark`, so reruns change some voxels (52–57 of 80 frames identical on 20 val samples) but not the metrics (the E0 rerun matched to 0.01). With deterministic settings the trunk is exactly reproducible across processes, and the WP5b code changes leave the plain trunk's output identical to the original code on all 80 frames checked (13 Oct).
- **The Gaussian centre term is what makes masks learnable.** Overfit checks on 29 training samples, 40 epochs: dot-product masks stalled at dice 0.25; with the centre term dice reached 0.52 and was still rising. Both runs still had the history problem and a 1-frame trunk, so the absolute values understate what the branch can do.

### WP5 Alternative model: the trunk's anchors as panoptic queries (proposed 12 Oct)
Instead of a separate head with its own 200 queries, SparseWorld-TC's own 600 anchor queries become the panoptic queries. **Anchor q in frames 0–3 is one object's tube, and its index is the instance ID**, so IDs hold across the forecast without a second decoder. This is the full version of ablation A7 and the main alternative to the WP4 tube head; E1 compares the two.

```
images + ego plan ─► backbone ─► SparseWorld-TC decoder, 6 layers (unchanged structure)
                                   600 anchors/frame × 4 frames, temporal attention
                                   (+ zero-initialised tube embedding per anchor index)
                                        │ every layer, per anchor
             ┌──────────────────────────┼───────────────────────────────┐
     existing: 128 points + 17-class    new: instance class         new: per-frame mask
     scores per point (geometry,        (10 things + no object,     embedding, centre, size
     stuff labels)                      shared over the tube)       → mask over all points
             └──────────────────────────┴───────────────┬───────────────┘
                                                        ▼
                     Hungarian matching of 600 anchor tubes ↔ GT object tubes (training)
                     Mask2Former panoptic merge (inference) → class + ID per voxel
```

| Part | Design |
|---|---|
| Queries | The 600 anchors per frame; a tube is one anchor index across the 4 frames. A learned embedding per anchor index, shared over frames and initialised to zero, so the trunk starts exactly as released |
| Instance class | Per anchor after every trunk layer: 10 things + no object, averaged over the 4 frames into one label per tube |
| Mask, centre, size | Per anchor and frame: a mask embedding m, a centre c = the anchor's own point centroid + a learned offset (a natural reference point), and a per-axis size s |
| Mask logit | Over all 76,800 points of the frame: m · E(x) − ½‖(x − c) / s‖², with E(x) as in WP4. A bus need not fit into one anchor's 128 points, and an anchor need not sit on its object |
| Stuff labels | The anchors' existing per-point class branch, unchanged. Things and stuff are both predicted by the original queries |
| Inference | As in WP4: assignment over the tube, ID = anchor index + 1, overlap filter, voxel vote, stuff from the per-point classes |

**Training.**
- **Joint, not frozen.** The anchors' features have to become object-aware. Start from the released weights with the backbone frozen; the trunk trains at 2e-5, the new branches at 1e-4.
- **Losses.** The original Chamfer + focal loss stays on all points, which keeps geometry and semantics honest (RQ1). The WP4 instance losses (class, mask BCE + Dice over the tube, centre L1) ramp in, with deep supervision on all 6 layers.
- **Matching.** 600 anchor tubes against the GT object tubes on 2·class + 5·BCE + 5·Dice + 5·centre. Because centres start at the anchors' own points, nearby anchors are preferred.
- **Reuse.** `models/panoptic/` targets, matcher, losses and the inference merge work with K = 600.

**Why it could beat the tube head.**
- **Direct image evidence.** Each anchor samples camera features at its own points across the history; the head only sees final anchor features.
- **RQ3 becomes testable.** Instance supervision reaches the forecast itself, so its effect on moving objects shows in dynamic-class IoU.
- **Lighter.** About 1M new parameters instead of 10.1M, and the claim that the world model's own scene queries become object tubes.

**Risks.**
- **Semantics may drop (RQ1).** Guarded by the kept scene loss, the low trunk learning rate and the zero-initialised additions; mIoU is measured at every evaluation.
- **Anchors get two jobs.** They still tile the scene for geometry while some follow objects. Masks over all points loosen that coupling.
- **Cost.** With the trunk training, a step takes several times S1's 0.6 s, so development runs use the 25% subset.

**Fallback variant (WP5b): extra object anchors.** About 200 extra anchors of the same type run through the same trunk layers beside the 600 scene anchors. The scene anchors keep their original job; the object anchors are matched and predict class and masks as above. This avoids the double role at about a third more trunk compute; it is the choice if WP5 hurts mIoU.

| | Tube head (WP4) | Anchors as queries (WP5) | Extra object anchors (WP5b) |
|---|---|---|---|
| Queries | 200 new, own decoder | The paper's 600 anchors | 200 new, inside the trunk |
| Image access for objects | Indirect | Direct | Direct |
| Trunk trainable | No (S1, S2) | Yes | Yes |
| New parameters | 10.1M | About 1M | About 1–2M |
| Main risk | Capped by the frozen forecast | Semantics, double role | Compute |

**Checks before building (frozen released model):**
- **C1, anchor persistence (done 13 Oct, `tools/panoptic/check_anchor_tubes.py`).** For each GT object, find the anchor whose points cover most of it at 0 s and at 3 s, and measure how often the index stays the same. Result on the first 1,500 val samples (18,427 objects present at 0 s and 3 s):
  - **Objects are spread over several anchors.** At 0 s an object is covered by 5.1 anchors on average (median 4).
  - **The dominant anchor changes between frames.** The 0 s dominant anchor is still dominant at 1 / 2 / 3 s for 15% / 11% / 9% of static objects and 15% / 7% / 4% of moving ones. At 3 s only 6% of an object's points come from it.
  - **Conclusion.** The trunk rearranges its anchors in every forecast frame; an index does not follow an object, not even a parked one. WP5 would have to create identity purely through training, against the anchors' tiling job, so the double-role risk is the main risk. **WP5b (object anchors with their own identity) is the more promising version, and comes first if this direction is pursued.**
- **C2, probe.** Train only the new per-anchor branches on the frozen trunk for a few thousand steps on the 25% subset. If matched anchors already reach usable masks, WP5 can start with light fine-tuning.

| File (planned) | Change |
|---|---|
| `models/sparse_world_transformer.py` | Return `query_feat` after every layer (deep supervision); optional zero-initialised tube embedding; per-anchor instance-class, mask and geometry branches next to `cls_branch` / `reg_branch` |
| `models/sparse_world_anchor_panoptic.py` | `SparseWorldAnchorPanoptic`: the instance losses and inference from the anchors, reusing `models/panoptic/` |
| `configs/panoptic/sw-tc-pano-q.py`, `sw-tc-pano-qprobe.py`, `sw-tc-pano-qobj.py` | WP5 joint training; C2 probe (trunk frozen); WP5b |
| `tools/panoptic/check_anchor_tubes.py` | C1 |
| `tests/test_anchor_panoptic.py` | Shapes, zero-initialised start equals the released trunk's output, matching over 600 tubes |

**Done when:** C1 and C2 are measured, and WP5 trained on 25% has been compared with S2 on VPQ, PQ per horizon, mIoU (RQ1) and dynamic-class IoU (RQ3), deciding which model goes into E1 and E2.

**WP5b status (13 Oct): code and tests done; training waits for S3.**

| File | What it does |
|---|---|
| `models/sparse_world_transformer.py` | The decoder returns every layer's features when asked. `set_num_scene_queries` blocks scene → object attention in both the temporal attention and the distance-biased self-attention |
| `models/sparse_world_head.py` | `num_obj_queries`: object anchors with learned start points and features (zero-initialised, like the scene anchors' features), run after the 600 scene anchors. The outputs split into the scene part (original keys, so the semantic loss and `get_occ` are unchanged) and `obj_*` |
| `models/panoptic/object_anchor_head.py` | `ObjectAnchorHead`: after every trunk layer, one class per tube and, per frame, a mask embedding, a centre (the anchor's point centroid + a learned offset) and a size. Reuses `TubeQueryHead`'s point embeddings, matching, losses and inference. 0.42M parameters (tube head: 10.1M) |
| `configs/panoptic/sw-tc-pano-qobj.py` | 200 object anchors; trunk trainable with the backbone frozen (forecaster and image neck 2e-6, S3's rates since recipe test R2; object-anchor embeddings and branches 1e-4); instance loss ramped over 2,000 steps; 25% of the samples, 6 epochs, from the released weights, so it compares with S1 |
| `tests/test_object_anchors.py` | No own decoder; one prediction stage per trunk layer; finite losses with gradients; learns a toy scene and keeps one ID per object across frames |

- **Scene anchors are unaffected, up to floating-point noise.** With the released weights, the first layer's position encoding is identical and the image sampling differs by 2.3e-5 (the CUDA kernel runs a batch of 800 instead of 600 anchors). The attention steps add no further difference. The noise grows through the 6 refinement layers to at most 0.8 in one class logit on 1 of 3 samples, with identical voxels on the other 2; two copies of the plain trunk agree exactly.
- **Training works on real samples.** 52.6M trainable trunk parameters, the backbone frozen, gradients reaching trunk, branch and object-anchor embeddings. 2.5–3.2 s per step on a GPU shared with S3 (about 1.6 s expected alone), 8.3 GB.

**Mask2Former inside the trunk (19 Oct, from the plan agreed that day).** You asked for the trunk itself to give the panoptic output, with its anchors kept as they are (learned start points, 128-point sets, predicted deltas) and its VGGT-like cycle kept. So Mask2Former's queries became tokens in that cycle, like VGGT's camera tokens: 200 instance tokens per frame (token k in every frame = one tube), started as the anchors are (learned embedding, the frame's time embedding, an MLN of the ego plan).
- **Per trunk layer:** after each layer they take one step of global attention over all frames' tokens, masked cross-attention to their frame's anchors (inside their last mask), self-attention within the frame and an FFN. They predict one class per tube and per-frame masks over the trunk's points (mask embedding · point embedding − ½‖(x − c)/s‖², positions and class scores detached, S3's lesson).
- **Feedback:** the anchors read their frame's tokens back through a cross-attention scaled by a gate per layer that starts at zero. With the gates at zero the trunk's outputs equal the released ones exactly, in all six layers (checked on a val sample). No separate head: `SparseWorldPanoptic(instance_head=None)` uses the trunk's tokens.
- **Tests:** `tests/test_instance_tokens.py` (silent start, training through the anchors' features, a toy scene with one ID per object). Smoke test: 207 new tensors, 37 losses per step, about 2 s per step and 6.7 GB on a shared GPU.
- **Variants for later:** stuff as tokens too (MaskFormer panoptic), hard point-to-token assignment (kMaX), explicit trajectory tokens, tokens with their own point sets; and, if step 1 works, training the whole architecture from scratch (about 4 days for 24 epochs on hpcgpu10).
- **Run `work_dirs/m2f/` (from 19 Oct 19:10, 25%, 6 epochs, A5's seed 2 benched for it).** 1.29 s per step, 8.5 GB per GPU. Epoch 1 on the 300 samples: VPQ 1.6 against A5's 2.8 at the same point (object PQ 2.7 / 1.9 / 1.1 / 0.7 against 4.4 / 3.1 / 2.5 / 1.2), trunk mIoU 27.4 at 0 s (A5's frozen trunk: 27.0), IoU 48.2 (48.6). The instance losses only reach full weight at step 2,000, and by step 2,300 they equal A5's (Dice 2.29 against 2.25). Two signs: the Dice is flat over the six steps (2.28–2.30; A5's decoder goes 2.36 → 2.25), and the gates stay near zero (−0.04 to 0.02, the feedback weights at their initial values), so the anchors hardly read the tokens yet. Epoch 2: VPQ 2.3 against A5's 3.0 (object PQ 3.6 / 2.4 / 1.8 / 1.1 against 4.2 / 3.3 / 2.7 / 1.4), IoU 48.1, trunk mIoU 27.2; the Dice still flat over the steps (2.30 → 2.28), the gates still within ±0.05. Epoch 3: VPQ 3.1 against A5's 3.3 (object PQ 4.6 / 3.5 / 2.3 / 1.8 against 5.0 / 3.8 / 2.5 / 1.6, ahead at 3 s), still climbing about 0.8 per epoch while A5 levels off; IoU 48.1 / 47.3 / 46.3 / 44.9, trunk mIoU 27.2; Dice 2.20 → 2.19 over the steps; gates −0.06 to 0.02. Epoch 4: VPQ 3.1 again against A5's 3.4 (object PQ 4.8 / 3.4 / 2.4 / 1.9 against 5.2 / 3.7 / 3.0 / 1.7), so the climb stalled; IoU 48.0 at 0 s, trunk mIoU 27.1 / 24.0 / 21.9 / 20.3 (the frozen trunk: 27.0 / 23.8 / 21.6 / 19.8); the first refinement over the steps (Dice 2.19 → 2.12); gates −0.06 to 0.02. Epoch 5: VPQ 3.2 against A5's 3.4 (object PQ 4.6 / 3.5 / 2.8 / 1.9 against 5.1 / 3.8 / 3.0 / 1.6); the refinement over the steps grows (Dice 2.13 → 2.02); gates −0.07 to 0.03.
- **Full val (20 Oct): VPQ 5.3 against A5's 5.6**, object PQ 7.2 / 5.6 / 4.5 / 3.7 against 7.5 / 5.7 / 4.8 / 3.9, but AP higher at 1–3 s (20.1 / 15.5 / 12.7 against 19.6 / 15.2 / 11.9); semantics unchanged (mIoU 30.9 against 31.1 at 0 s, 23.2 against 23.1 at 3 s), IoU 0.2 lower. So moving the queries into the trunk's cycle, as built, does not beat the head after the trunk at this budget: the anchors never read the tokens (gates within ±0.07) and the steps only began to refine in epoch 4. The two-level masks (below) are the next test of the same architecture.

**Masks in two levels (19 Oct, your idea; `models/panoptic/two_level_tokens.py`, `configs/panoptic/sw-tc-pano-m2f2l.py`).** A token first predicts which anchors hold its object, then which points of those anchors do.
- **The anchors are not object-shaped** (`check_anchor_purity.py --two-level`, frozen trunk, 300 val samples, a point on an object when its voxel is): an object's points lie in 4.9 anchors at 0 s (car 6.4, pedestrian 3.8), and 93% of those anchors' points are not on it (car 86%, pedestrian 96%). Anchors with at least 10% of their points on the object hold only 33% of it (pedestrians 16%), but the 4 / 8 / 16 anchors with the largest share hold 95 / 99 / 100%. The same at 1–3 s. So the anchor level says *whether* an anchor holds any of the object (binary), not how much, and the point level does most of the separating, among about 600 nearby points instead of 76,800.
- **Model (`TwoLevelTokens`, a subclass of the instance tokens):** per token and frame, an anchor mask over all anchors (an anchor embedding from its feature, centre, mean class scores and point spread; the token's Gaussian widened by the anchor's spread), trained with BCE and Dice on every anchor. It replaces the unsupervised anchor logits as the next step's attention mask. The point mask keeps the instance tokens' formula, but is trained on every point of the token's top 16 anchors (its object's own anchors first, then its highest-scoring ones) instead of 3,136 points sampled over the frame, where a pedestrian got one or two. Matching adds the anchor masks and the point masks over each object's own anchors to the class and centre costs. At inference a point can join a token only through one of its top 16 anchors whose anchor mask passes 0.5 (`TubeQueryHead._gate_probs`, a no-op for the other heads).
- **What it cannot fix:** inside an anchor, points still differ only by position and class scores, and the position term is an axis-aligned ellipsoid, a poor fit for cars at an angle in a parked row. A heading in that term is the next step if crowded scenes stay the main loss.
- **Tests:** `tests/test_two_level_tokens.py` (anchor counts, the matching cost against its per-object definition, the gate at inference, finite anchor masks with one point per anchor, a silent start with every loss reaching its modules and the trunk's features, a toy scene learned with one ID per object). All 30 tests pass.
- **Smoke test on real samples:** the trunk refines its point sets coarse to fine (1, 4, 16, 32, 64, 128 points per anchor over the six layers), so the anchor's spread is the biased one (0 for one point, not NaN). 49 losses per step, all finite; peak 8.2 GB. On a GPU shared with m2f: 2.59 s per step against m2f's 2.12 s on the same samples (the matching cost as three matrix products: 0.14 s, against 1.58 s as a loop over objects), so about 1.6 s per step and 6 h for the run on free GPUs.
- **Run:** the same recipe as m2f (25%, 6 epochs, `work_dirs/m2f2l/`), queued right after it, so the two differ only in the masks; then A5's seed 2 and A6. Started 20 Oct 01:13: 1.40 s per step (m2f: 1.29), 9.8 GB per GPU.
- **Epoch 1 (300 samples):** VPQ 2.2 against m2f's 1.6 and A5's 2.8 at the same point (object PQ 3.3 / 2.7 / 1.4 / 1.2 against m2f's 2.7 / 1.9 / 1.1 / 0.7). The anchor masks refine over the steps from the start (anchor Dice 2.92 → 1.89), the point masks a little (2.77 → 2.66; not comparable with m2f's, which are on sampled points). But the forecast drifts more than in m2f: trunk mIoU 26.6 / 23.6 / 21.6 / 20.1 (m2f 27.4 at 0 s, the frozen trunk 27.0), IoU 47.7 at 0 s (48.2, 48.6), stuff PQ 20.1 (20.5); gradient norm 81 against m2f's 46. Gates −0.05 to 0.04.
- **Epoch 2:** VPQ 2.5 (m2f 2.3, A5 3.0), object PQ 3.6 / 2.8 / 2.1 / 1.5 (m2f 3.6 / 2.4 / 1.8 / 1.1), but the forecast still sliding: IoU 47.3 at 0 s, stuff PQ 19.6; trunk mIoU steady at 26.7, so the watchdog would not have stopped it. **Benched at 03:23** (resumable from `work_dirs/m2f2l/epoch_2.pth`, see `BENCHED` there) for **m2f2l-g01** (`configs/panoptic/sw-tc-pano-m2f2l-g01.py`): the same model with a tenth of the instance gradient into the trunk's features (`trunk_grad_scale=0.1`), so the masks are judged on an intact forecast. Then A5's seed 2 and A6.
- **m2f2l-g01, epoch 1 (300 samples):** the forecast intact (IoU 48.5 / 47.6 / 46.5 / 45.1, released 48.6 / 47.7 / 46.6 / 45.2; trunk mIoU 27.3 at 0 s, stuff PQ 20.9) and VPQ 2.5, the best epoch 1 of the in-trunk runs (m2f2l 2.2, m2f 1.6; A5 2.8): object PQ 4.1 / 3.1 / 1.9 / 0.8 against A5's 4.4 / 3.1 / 2.5 / 1.2. Gates −0.02 to 0.04.
- **m2f2l-g01, full val (20 Oct): VPQ 4.9**, below m2f (5.3) and A5 (5.6): object PQ 6.6 / 5.2 / 4.2 / 3.3, AP 26.0 / 19.7 / 14.7 / 11.7, car PQ 16.8 / 7.5; IoU intact (51.3 at 0 s) but merged mIoU 30.5 (m2f 30.9, A5 31.1). The 300-sample scores had tracked m2f's (VPQ 2.5 / 2.7 / 2.7 / 3.2 / 3.0 over epochs 1–5). The anchor masks learned and refined over the steps (anchor Dice 2.56 → 1.44 at the end), the point masks less (2.47 → 2.20); final gates −0.03 to 0.08. A cheap next check is the inference gate: a point joins a token only through its top 16 anchors whose anchor mask passes 0.5, which may cut recall (an inference-only rerun with a lower `anchor_thr`).

**Where the heads lose objects (20 Oct, `tools/panoptic/error_breakdown.py`, full val).** Every true object per frame is put in one group by the evaluator's own matching. At 0 s, for the main model (S2 + MLN): 61.7% are lost to the forecast (its object voxels cover at most half of them with the right class, so no head can find them; 76.8% at 3 s, pedestrians 86% → 98%), 17.1% are found, and the head misses the rest as bloated 9.7% (one ID covers the object but more than half of the ID lies off true objects: the forecast's padding, stuff or free space), partial 5.0%, split 2.5%, merged with other objects 2.3%, unclaimed 1.8%; plus 31 false positives per 100 objects that lie off the objects. A5, m2f and the two-level model lose the same way; m2f bloats most (12.3%) and the two-level gate leaves the most unclaimed (5.1%). Object voxels without an ID cost nothing in PQ, so the bloat is the head's largest avoidable loss.

**Single-class anchors with instance prototypes, trained from scratch (20 Oct, your design; `models/panoptic/anchor_prototypes.py`, `configs/panoptic/sw-tc-pano-proto.py`).** Each anchor predicts one class, 200 prototypes (instances) run in the trunk's cycle, and each anchor belongs to the prototype that dominates its similarities, which gives the panoptic labels.
- **Why the anchors must change, not just the head:** on the released trunk a perfect anchor-to-object assignment reaches only VPQ 2.8, because anchors are not object-shaped (an object's points lie in about 5 anchors, 93% of whose points are something else). The trunk's own losses never asked for purity: point positions follow a class-blind Chamfer distance, and a point's class target is its nearest voxel's. So the design adds pressure on the geometry.
- **Trunk (`transformer.anchor_class`):** each anchor outputs one class distribution (17 logits) and each point an occupancy logit; p(point has class c) = sigmoid(o_p) · softmax(z)_c, returned as logits so the trunk's focal loss and occupancy decoding run unchanged (computed in log space, so a ruled-out class keeps a gradient). A point whose voxel disagrees with its anchor's class can only lower its own occupancy, so stray points drop out. `sem_pull`: a Chamfer distance within each class beside the class-blind one (each class moved 1 km along z, so one knn per direction pairs points only with voxels of their anchor's class), on from iteration 2,000, ramped over 8,000.
- **Prototypes (`AnchorPrototypes`, built on the instance tokens):** prototype k in every frame is one tube; after each trunk layer a global step over all frames, a cross-attention to the anchors the prototype owns (kMaX's k-means attention), a step within the frame and an FFN. Similarity s(k, a) = t · cos(P q_k, E e_a) − ½ Σ (c_a − μ_k)² / (s_k² + σ_a²), with t learned (starts at 10) and the anchor's spread σ_a widening the prototype's Gaussian; a softmax per anchor over the 200 prototypes and a 'none' slot. Gated feedback into the anchors starts at 0.1, not 0 (from scratch there is no released behaviour to keep).
- **Supervision:** Hungarian matching on class, ownership (log-likelihood and Dice of the anchor shares) and centre; per anchor a cross-entropy over prototypes and 'none' whose targets are the share of its points on each matched object; Dice per matched prototype; centre L1; deep supervision over the 6 steps. **Instance pull:** a Chamfer distance between the final points of the anchors a matched prototype owns and its object's voxels; a prototype that owns no anchor takes its most similar one, so every object gets an anchor (on from iteration 5,000, ramped over 10,000).
- **Inference:** the trunk's occupancy and anchor classes as usual; each object anchor's points take the kept prototype that owns the anchor, voted onto voxels (`merge='semantic'`: the trunk's classes stay).
- **Training:** the image backbone and neck from the released model (`work_dirs/init/sw-tc-small-encoder.pth`; backbone frozen, neck at 0.1×), everything else from random weights; all the training data, 24 epochs (the released model had 70), AdamW 1e-4 with the original warm-up, cosine schedule, fp16 and gradient clip 35, batch 3. No watchdog stop (`train_watch.sh proto … 24 0`), only the per-epoch 300-sample scores.
- **Checks:** `tests/test_anchor_prototypes.py` (one class shared by an anchor's points with a gradient for ruled-out classes; the class-aware Chamfer on CUDA; ownership, attention masks and every loss reaching its modules, the pull reaching the points; a toy scene learned with one ID per object). All 38 tests pass. Smoke tests on real samples: 38 losses, finite also with both pulls on from step 0, 6.9 GB; 2.5–2.8 s per step on a shared GPU, so about 1.65 s and 4.3 days on free GPUs.
- **Run:** queued to start when A6's K = 100 run finishes training (20 Oct, about 16:40), so about 25 Oct; the other A6 runs follow. **A fair verdict needs the plain architecture retrained on the same schedule**, since the released model trained 70 epochs; that control is the next decision once this run's epochs show whether the anchors purify (`check_anchor_purity.py --two-level --config … --weights …` on its checkpoints).
- **Epochs 1–3 (300 samples):** trunk mIoU 8.7 → 11.3 → 13.4 at 0 s (the released model: 27.0), IoU 27.3 → 29.4 → 31.7 (48.6), object PQ 0.0 → 0.2 → 0.7, VPQ 0.0 → 0.1 → 0.2. Ownership loss flat (1.4–1.6, as it must be while anchors are mixed: mixed anchors have mixed targets), Dice 3.27 → 2.85, instance pull 3.9 → 3.2 since it reached full strength.
- **Outage, 21 Oct 06:27:** in epoch 4 every process of this user lost access to the NFS home (`Permission denied` on reading scripts, no error could be written), so the training stopped silently and the queue's later runs failed at once. Resumed from `epoch_3.pth` at 11:15 on the same schedule (`queue_proto_resume.sh`: it resumes from the newest checkpoint after a 10-minute pause whenever training stops before epoch 24, up to 6 times; `WATCH_FROM` in `train_watch.sh` starts the watchdog at the resumed epoch). Fixed on the way: `AnchorPrototypes` counts its ramps from iteration 0 (restored with `num_iters`), not from the resumed process's first step.
- **Purity of the kept points at epoch 3** (`check_anchor_purity.py --two-level --kept-only`: only points above the score threshold and within 3 m of their anchor's centre, which alone make voxels; 100 val samples, 0 s): the share of an object's kept points in anchors at least half on it is 32% against the released trunk's 12% (cars 45% against 26%), and the kept points off the object in the anchors that touch it 79% against 88%. So the anchors purify where the forecast finds objects, but it finds few yet: 325 objects with kept points against the released trunk's 1,107 on the same samples (pedestrians 67 against 490), likely the easy ones. At 3 s the gain is smaller (cars 16% against 9%). Counting every point instead (stray points the occupancy logit has switched off included) hides this: 7% against 5%.
- **Epoch 4 (21 Oct 15:41):** trunk mIoU 14.7 / 13.1 / 11.0 / 9.3, IoU 32.0 at 0 s, object PQ 0.7 at 0 s, VPQ 0.3. The forecast's gains shrink each epoch (mIoU +2.6, +2.1, +1.3). Kept-point purity keeps rising at 0 s: 39% of an object's kept points in anchors at least half on it (cars 53%; epoch 3: 32% and 45%; released trunk 12% and 26%), but on no more objects (306 with kept points on the 100 samples). Gates 0.10–0.20 (from 0.1: the anchors use the prototypes), similarity scale 10.9.
- **Epoch 5 (21 Oct 19:54):** VPQ 1.4 (epoch 4: 0.3), object PQ 2.2 / 1.6 / 1.2 / 0.4; trunk mIoU 15.9 / 13.7 / 12.2 / 10.4; IoU 31.5 and stuff PQ 7.8 at 0 s, both slightly down. The forecast now keeps points on more objects (447 on the 100 samples, cars 306; epoch 4: 306 and 205) and the purity holds at 0 s (38% of an object's kept points in anchors at least half on it, cars 49%) and doubles at 3 s (21%, cars 27%; epoch 4: 10% and 12%). The ownership loss falls for the first time (1.37 → 1.27), with Dice 2.63 and the pull 2.58.
- **Epochs 6–7 (22 Oct 00:07, 04:21):** VPQ 1.1 then 2.3, object PQ 3.6 / 2.6 / 1.9 / 0.6 at epoch 7; trunk mIoU stuck near 16 at 0 s (16.0, 15.8), IoU 31–32. No restart since 21 Oct 11:15.
- **Part of that stall was my decoding, not the training (22 Oct).** A point's class scores are occupancy × its anchor's class probability, and the trunk keeps a point when one class score passes 0.5, so an anchor unsure between two classes (say 50/50 road and sidewalk) dropped even points it was sure were occupied. Decoding by occupancy (the sum of the class scores) on the anchor's most likely class (`test_cfg.pts.occupancy='anchor'`, and the same filter in `AnchorPrototypes.predict`), epoch 7 on the 300 samples: trunk mIoU 15.8 → 20.1 at 0 s and 11.1 → 14.9 at 3 s, IoU 32.3 → 39.1 and 29.3 → 36.3, stuff PQ 8.6 → 9.6, object PQ 3.6 / 2.6 / 1.9 / 0.6 → 3.4 / 2.9 / 2.4 / 1.7, VPQ 2.3 → 2.7. Inference only; `sw-tc-pano-proto.py` now decodes this way, so epoch 8 on and the final full-val scores use it (`ablations/proto_occ_class.py` gives the old decoding). The released model after 70 epochs: 27.0 and 48.6.
- **Epochs 5–7 under the occupancy decoding** (300 samples): trunk mIoU 19.8 / 20.2 / 20.1 at 0 s (14.5 / 14.6 / 14.9 at 3 s), IoU 38.0 / 38.6 / 39.1, object PQ 3.3 / 3.0 / 3.4 at 0 s, VPQ 2.2 / 2.3 / 2.7. So the semantic forecast has plateaued near 20 while the learning rate is still near its peak (cosine decay over epochs 8–24 to come); the instances keep improving. Kept-point purity at epoch 7 with the occupancy filter (100 samples): the share of an object's kept points in anchors at least half on it is 20% at 0 s against the released trunk's 12% (cars 33% against 26%, pedestrians 10% against 0%) and 12% at 3 s against 6% (cars 20% against 9%), over 1,555 objects with kept points (released: 1,107). The earlier, higher figures (38%, cars 45%) counted only the points the class-score filter kept, which dropped the unsure anchors.
- **Epoch 8 (22 Oct 08:39, the first scored with the occupancy decoding in training):** trunk mIoU 20.8 / 18.8 / 16.6 / 14.8, IoU 39.2 at 0 s, object PQ 3.4 / 2.4 / 2.0 / 1.6, VPQ 2.4; purity 22% at 0 s (cars 33%, pedestrians 12%), 12% at 3 s. Dice 2.44 and the pull 2.22 still falling; the first step's ownership loss rises (1.5 → 2.3 since epoch 1) while the last step's holds, so the steps specialise. Gates 0.09–0.22, similarity scale 12.1.
- **Epoch 9 (22 Oct 12:53):** trunk mIoU 20.6 / 18.6 / 16.9 / 15.2, IoU 39.2 / 38.9 / 38.0 / 36.6, object PQ 4.0 / 2.8 / 2.2 / 1.6 (the best yet at 0 s), stuff PQ 9.7, VPQ 2.6; purity 21% at 0 s (cars 32%), 14% at 3 s (cars 21%); the pull down to 1.99. mIoU has held at 20–21 since epoch 6, with the learning rate still at 69% of its peak.
- **Epoch 10 (22 Oct 17:07):** the best epoch yet on every instance number: object PQ 4.5 / 3.2 / 2.5 / 1.8, VPQ 2.9; trunk mIoU 21.1 / 18.9 / 17.2 / 15.4, IoU 39.7 at 0 s, stuff PQ 10.1. Purity flat (21% at 0 s, cars 32%; 13% at 3 s). Pull 1.86, Dice 2.37, ownership 1.25, all still falling. Diagram of the model: https://claude.ai/artifact/LqEpwVUbjXD8KW9nwWNaYm.
- **Epoch 11 (22 Oct 21:22):** VPQ 3.0 (best yet), object PQ 4.3 / 3.5 / 2.4 / 1.7; trunk mIoU 21.2 / 19.1 / 17.1 / 15.4, IoU 39.7 / 39.4 / 38.5 / 37.0, stuff PQ 10.2; purity 23% at 0 s (cars 36%), 13% at 3 s. The pull and the ownership loss tick up slightly (1.93, 1.34).
- **Epoch 12, halfway (23 Oct 01:37):** VPQ 2.9, object PQ 4.4 / 2.9 / 2.4 / 1.6; trunk mIoU 21.1 / 18.7 / 16.7 / 15.2 (flat since epoch 8), IoU 39.9 / 39.2 / 38.4 / 37.0, stuff PQ 10.0; purity 19% at 0 s (cars 31%), 13% at 3 s. Every instance loss lower (pull 1.66, Dice 2.35, ownership 1.22, class 0.45). The learning rate is now half its peak. Scored on full val as a midpoint (`work_dirs/proto-e12/`).
- **Halfway on full val (epoch 12, `work_dirs/proto-e12/`): VPQ 2.6** against A5's 5.6 and the main model's 6.5. Object PQ 4.2 / 2.6 / 1.8 / 1.4 (A5 7.5 / 5.7 / 4.8 / 3.9), but AP close to A5's (24.1 / 17.0 / 12.4 / 9.5 against 26.1 / 19.6 / 15.2 / 11.9): it finds and ranks objects nearly as well, and loses on voxel-accurate masks. The forecast is the gap: mIoU 23.7 / 21.2 / 19.0 / 17.2 against 31.1 / 27.8 / 25.3 / 23.1, IoU 43.3 against 51.4 at 0 s, stuff PQ 12.8 against 26.1, car PQ 12.4 / 3.3 against 19.4 / 8.3. The 300-sample check read mIoU 21.1 and VPQ 2.9 for the same checkpoint. Options put to you on 23 Oct: let it finish (about 25 Oct), the plain-architecture control from scratch (about 4 days), or the same design warm-started from the released trunk (only the class/occupancy head and the prototypes new; 25%, 6 epochs, about 7 h; directly comparable with A5 and m2f).
- **Epoch 13 (23 Oct 06:13):** VPQ 2.5, object PQ 4.1 / 2.8 / 1.7 / 1.3, trunk mIoU 21.5 / 19.3 / 17.7 / 16.0, IoU 39.5; purity 23% at 0 s (cars 36%) and up to 15% at 3 s (cars 25%).
- **Epoch 14 (23 Oct 10:28):** VPQ 2.9, object PQ 4.2 / 3.4 / 2.2 / 1.5, trunk mIoU 21.3 / 19.1 / 17.2 / 15.8, IoU 39.7, stuff PQ 10.0; purity 23% at 0 s (cars 35%, pedestrians 13%), 15% at 3 s. The plateau since epoch 8 holds (mIoU 20.6–21.5, VPQ 2.4–3.0 on the 300 samples).
- **Why VPQ is low, measured on the epoch-12 predictions (23 Oct).** VPQ = SQ × RQ: SQ 62.4 against A5's 62.6, RQ 4.2 against 8.7, so matched objects are segmented as well as A5's and half as many are matched. The forecast loses the same share of objects at 0 s (61.1% against 61.9%); the extra loss is **bloat**, 17.7% of the objects at 0 s against 10.1% (cars 21.9% against 11.0%): ownership is per anchor, anchors on an object hold about 87% other points, and with one class per anchor every kept point of an owned car anchor becomes a car voxel with the owner's ID.
- **Step 0, inference only (epoch 14, first 1,000 val samples, `work_dirs/proto-step0/`):** as decoded VPQ 2.0 (found 4.2%, bloated 20.8%, unclaimed 4.0%); hole filling off 1.1 (bloated 10.0% but unclaimed 17.3%: most object voxels take their ID from a neighbour); trunk padding off 1.1; an ownership floor of 0.5 2.1; a centre gate at 1.0 sizes 2.2; at 1.5 or 2.0 sizes, or a score threshold of 0.3, no change. Every setting that shrinks bloat turns the objects into unclaimed ones; none finds more. So the fix needs training, and the hole filling must not hand an owner's refused points its ID back: `TubeQueryHead._vote(veto=...)` keeps voxels whose kept points were mostly refused by their owner out of the filling (`AnchorPrototypes.predict`, on by default when a gate refuses points; no effect otherwise).
- **Epoch 15 (23 Oct 14:47):** the best yet: VPQ 3.4, object PQ 4.6 / 3.4 / 3.0 / 2.3, IoU 40.3, trunk mIoU 21.5; purity 24% at 0 s (cars 39%). **Paused at 14:48** for the warm-start run (decided 23 Oct); `queue_warm.sh` resumes it from `epoch_15.pth` afterwards, then the A6 runs.
- **Warm start with point-level ownership and explicit occupancy (`configs/panoptic/sw-tc-pano-proto-warm.py`, `work_dirs/proto-warm/`, from 23 Oct 14:52):** (1) `point_masks`: each point of an owned anchor also decides whether it belongs to the owner's object (mask embedding · point embedding + the owner's position term), trained with BCE and Dice on every point of each matched prototype's top 16 anchors (owned ones first); refused points get no ID and are vetoed from the hole filling. (2) `anchor_losses`: occupancy trained as "a correct voxel of its anchor's class" (BCE), the anchor's class towards its points' class histogram (soft cross-entropy). (3) The released checkpoint with each class head turned into one class per anchor (`tools/panoptic/convert_anchor_class.py`: the mean of the per-point class rows; occupancy starting at 0.8); the released trunk at a fifth of the rate, the new heads and the prototypes at the full rate; 25%, 6 epochs. The conversion alone, before training (300 samples): trunk mIoU 22.1 / 19.4 / 17.8 / 16.5 (released 27.0 / 23.8 / 21.6 / 19.8), IoU 50.8 (48.6), stuff PQ 10.8. Tests: 43 pass (`tests/test_anchor_prototypes.py`: the explicit losses, the point gate, point masks learning a toy scene, the conversion, the veto).
- **proto-warm, epoch 1 (23 Oct 16:07; 1.50 s per step, 9.9 GB):** trunk mIoU 22.7 / 20.0 / 18.4 / 16.9 (22.1 at the start), IoU 50.1 / 49.2 / 48.1 / 46.8, stuff PQ 12.6, object PQ 2.6 / 1.9 / 1.5 / 0.7, VPQ 1.7 (A5 2.8, m2f 1.6, m2f2l-g01 2.5 after their first epochs). Kept-point purity still the released anchors' (7% of an object's kept points in anchors at least half on it, cars 16%; 93% of the points in its anchors off it): the occupancy has not yet learned to drop foreign points. Gates 0.07–0.12. The point gate on and off on those 300 samples: bloated 4.7% / 5.7% (the from-scratch model on 1,000 samples: 20.8%), off-object false positives 7.9 / 8.1 per 100 objects (31.5), but unclaimed 16.6% / 14.5% (4.0%): bloat is gone, mostly through the warm start and the explicit occupancy, and the open problem is that one epoch in the prototypes own too few of the objects' anchors.
- **proto-warm, epoch 2 (17:17):** VPQ 2.5 (A5 3.0, m2f 2.3, m2f2l-g01 2.7 at their epoch 2), object PQ 4.2 / 2.9 / 2.1 / 1.4, trunk mIoU 25.0 / 22.3 / 20.1 / 18.5 (+2.3 at 0 s), IoU 49.3, stuff PQ 14.3; purity 11% at 0 s (cars 23%; epoch 1: 7% and 16%).
- **proto-warm, epoch 3 (18:26):** VPQ 2.9 (A5 3.3, m2f 3.1, m2f2l-g01 2.7 at their epoch 3), object PQ 4.5 / 3.4 / 2.6 / 1.7, trunk mIoU 25.4 / 22.8 / 20.7 / 18.7, IoU 48.7, stuff PQ 14.4; purity flat (12% at 0 s, cars 23%). The instance pull is at full strength (2.72) and the gradient norm up to 92.
- **proto-warm, epoch 4 (19:35):** VPQ 2.6 (A5 3.4 at epoch 4), object PQ 4.3 / 3.0 / 1.9 / 1.1, trunk mIoU 25.1 / 22.3 / 20.5 / 18.7, IoU 48.8, stuff PQ 15.1; purity 13% at 0 s (cars 23%). Level with epoch 3 within the 300-sample noise.
- **proto-warm, epoch 5 (20:43):** VPQ 2.7 (A5 3.4), object PQ 5.1 / 2.7 / 1.7 / 1.3, trunk mIoU 25.1, IoU 48.7, stuff PQ 14.7; purity 13% at 0 s (cars 24%).
- **proto-warm on full val (23 Oct): VPQ 4.0** (from scratch at epoch 12: 2.6; A5 5.6; m2f 5.3; m2f2l-g01 4.9). Object PQ 5.8 / 4.3 / 3.5 / 2.9, AP 24.2 / 17.7 / 13.3 / 10.4, car PQ 15.1 / 6.2; VPQ SQ 62.2, RQ 6.4 (A5 8.7). The forecast's geometry now beats the released trunk (IoU 51.7 / 50.5 / 49.2 / 47.5 against 51.4 / 50.2 / 48.8 / 47.0) while single-class anchors still cost semantics (mIoU 28.3 / 25.4 / 23.2 / 21.2 against 31.1 / 27.8 / 25.3 / 23.1; stuff PQ 18.9 against 26.1). ID switches 1.3% (every other model 0.1–0.2%). Object breakdown at 0 s (`work_dirs/proto-warm/error_breakdown.md`): lost to the forecast 57.4% (A5 61.9%: this forecast keeps more objects for a head to find), found 10.3% (13.6%), unclaimed **8.0%** (3.4%; barriers 15.1%), bloated 12.7% (10.1%; from scratch 17.7%), merged 4.5%, partial 4.8%. So the head is the gap: the prototypes own too few of the objects' anchors, or the point gate refuses too much; the decoding is swept first (`work_dirs/proto-warm/infer_sweep.log`, 1,000 samples). **No decoding helps** (24 Oct, 1,000 samples): every setting gives VPQ 2.5 and finds 5.2–5.3% of the objects at 0 s. Lowering the point gate moves objects from unclaimed to bloated (gate 0.5: unclaimed 11.2%, bloated 12.2%; 0.3: 7.9% and 14.2%; off: 5.6% and 15.5%); without the veto 8.8% and 13.5%; a prototype score threshold of 0.3 changes nothing. So the point masks cannot tell an object's points from its neighbours': the same limit as A5's and m2f's masks, which all build on the same point features (anchor feature, position, class scores).
- **Image features at every point (24 Oct, your choice of option 1; `configs/panoptic/sw-tc-pano-proto-warm-img.py`, `work_dirs/proto-warm-img/`).** After the last decoder layer each anchor point is moved into the current ego frame, projected into the current frame's six cameras (views 0–5; the loader appends the sweeps after them) and samples FPN level 0 (stride 8) reduced to 32 channels by a 1×1 convolution, averaged over the cameras that see it (`AnchorPrototypes.sample_images`, called from the decoder; the points detached). The point masks embed it beside the anchor feature, position and class (`_embed_points`). On a real sample 91.1% of the points are seen by a camera. Everything else as proto-warm (25%, 6 epochs), so the two differ only in this. Smoke test: 50 finite losses, 9.1 GB, about 3 s per step on a shared GPU. Tests: 44 pass (the sampler: a point ahead of a pinhole camera samples the image centre, a point behind it gets 0).
- **The from-scratch run, epoch 16 (24 Oct 03:02):** VPQ 3.7 (300 samples; epoch 15: 3.4), object PQ 5.1 / 4.0 / 2.9 / 2.4, IoU 40.0, trunk mIoU 21.6. Paused at 04:17 in epoch 17 for proto-warm-img (`queue_img.sh`; resumes from epoch 16 afterwards, then A6).
- **proto-warm-img on full val (24 Oct): VPQ 3.9, against proto-warm's 4.0 — the image features changed nothing.** Object PQ 5.6 / 4.3 / 3.4 / 2.7 (5.8 / 4.3 / 3.5 / 2.9), the same forecast (mIoU 28.3, IoU 51.7 at 0 s), and the same breakdown at 0 s (found 10.0% against 10.3%, unclaimed 7.9% against 8.0%, bloated 13.3% against 12.7%). Per-point evidence was not what the masks lacked.
- **What bloats every head (24 Oct, the first 2,000 val samples at 0 s, a one-off script, not kept).** A bloated or merged segment averages about 150 voxels for an object of about 55 (proto-warm-img 149 / 53, A5 155 / 58). Only a quarter of its extra voxels lie within one voxel of the object (24% / 28%), so padding and hole filling are not the cause; by label they are free space 60% / 65%, other objects 31% / 29%, stuff 9% / 6%. So the masks spread over the forecast's own false-positive object voxels. **The training never shows them those points:** a point's target is the object of its nearest true voxel within 0.6 m, and the points beyond are left out (the tube head samples only valid points; the point masks weigh them 0), while at inference the masks claim any kept point. The perfect head avoids this by labelling only voxels on true objects.
- **Far negatives (24 Oct): `far_negatives=True`** (`TubeQueryHead`, inherited by the instance tokens and both point-mask heads): the mask losses see every point, the far ones as no object's. Tested first on the strongest and cheapest model, A5's head on the frozen trunk (`configs/panoptic/ablations/a5_far_neg.py`, `work_dirs/a5-far-neg/`, 25%, 6 epochs, from 24 Oct 12:20, beside the from-scratch run on the same GPUs with its own port: `MASTER_PORT` in `train_watch.sh`). If it raises A5's 5.6, the same change goes to the main model (S2 + MLN, 6.5) and to the prototype model. Tests: 45 pass.
  - **Decoding to match (`veto_refused`, inference only, off by default):** A5's hole filling gives a thing voxel no query claims its neighbour's ID, so voxels whose points the masks refuse could get the ID back. With `veto_refused=True`, voxels where at least half of the kept points are refused (best mask below `mask_thr`) stay out of the hole filling; the trunk's padding voxels, which hold no points, are still filled (as `veto_fill` in the prototype model). After a5-far-neg's full-val eval, `infer_sweep.py` scores as trained / `veto_refused` / `fill_holes` off on a5-far-neg and A5 (`work_dirs/<run>/veto_sweep.log`). Tests: 46 pass.
- **A8, planned and approved (24 Oct): a TrackOcc head** (Chen et al., ICRA 2025, arXiv 2503.08471). `TrackOccHead(PerFrameQueryHead)`, after the frozen trunk as A5:
  - **Queries:** emerging queries per frame, and track queries propagated 0 → 1 → 2 → 3 s by the ego-plan MLN plus a predicted displacement of the reference point. A track keeps its object, so its ID holds by construction.
  - **Localization-aware loss:** L1 between each thing query's reference point and its object's centroid.
  - **Comparison:** with A5 (5.6) and A1 (per-frame queries, 6.6% ID switches), at 25% of the data and 6 epochs.
  - **Details:** `/home/alkhashe/.claude/plans/reactive-bubbling-biscuit.md`.
  - **Built (24 Oct):** `models/panoptic/trackocc_head.py` (`TrackOccHead`, `QueryPropagation`), `configs/panoptic/ablations/a8_trackocc.py`, `tests/test_trackocc_head.py` (track assignment, losses reaching the propagation, a toy overfit with one ID per object over time and a pedestrian that appears at t = 1). The tube head's `predict` gained a `_select_queries` hook, which the head overrides to output its tracks and new objects. Tests: 49 pass.
  - **Smoke test on real samples:** 29 losses, all finite; 11.6M parameters; peak 3.5 GB; a step takes 1.8× as long as A5's on the same shared GPU (1.9 s against 1.05 s), since the frames are decoded one after another.
  - **Run:** `work_dirs/a8-trackocc/`, queued to start when a5-far-neg finishes training (`MASTER_PORT=29512`, beside the from-scratch run). Far negatives are off, so it differs from A5 only in the head. born_thr / alive_thr / dup_iou are test_cfg keys, to tune afterwards with `infer_sweep.py`.
- **A8 on full val (25 Oct): VPQ 5.2 as trained, 5.4 with born_thr 0.5, against A5's 5.6.** Per frame it equals or beats A5: object PQ 7.7 / 5.9 / 4.9 / 3.9 and AP 28.4 / 21.5 / 16.5 / 13.0 (A5's AP at 0 s is about 26). At 0 s it finds 14.3% of objects (A5 13.6%), with 10.2% bloated, 2.4% unclaimed (A5 3.4%) and off-object false positives 31.6 to 33.2 per 100 objects (A5 28.1). The first evaluations crashed: `_vote` assumed IDs ≤ num_queries, and a TrackOcc frame holds tracks plus 64 emerging queries. Fixed and tested (50 tests pass). The sweep's RESULT line now prints ID switches; `work_dirs/a8-trackocc/switch_sweep.log` measures them and suppresses new IDs in later frames (dup_iou 0 / 0.2). The from-scratch run's epoch 17 on 300 samples: VPQ 3.4 (epoch 16: 3.7).
- **A8's ID switches came from duplicate tracks (25 Oct).** With born_thr 0.5 / alive_thr 0.4, A8 had 2206 ID switches (1.4%; A5 196). Suppressing new objects in later frames (dup_iou 0) left them at 2230, so the tracks were trading objects among themselves: two queries above born_thr on one object both started tracks, one won the object's voxels at 0 s and the other later. With `born_needs_segment` (inference only: a new object starts a track only if it keeps a segment after the frame's voting), switches fall to 105 (0.1%) and **VPQ reaches 5.7** (born 0.5 / alive 0.4; born 0.3 / alive 0.25: 5.6). Object PQ 7.7 / 5.8 / 4.8 / 3.8 and AP 28.2 / 20.9 / 15.7 / 12.5, against A5's VPQ 5.6. These are now the settings of `a8_trackocc.py`. A8 is level with A5 (+0.1 VPQ, the seed spread), with a higher AP and a few more objects found (14.2% against 13.6%).
- **A8 on all the data (decided 26 Oct):** `configs/panoptic/sw-tc-pano-s2-trackocc.py`, `work_dirs/s2-trackocc/`, 12 epochs from `a8-trackocc/epoch_6.pth`, trunk frozen, as S2 + MLN (6.5) from A5. Started 26 Oct at about 01:30, beside the from-scratch run (`MASTER_PORT=29513`), at 1.4 s per step; the first estimate is about 46 h while the GPUs are shared. The A6 runs follow both (`work_dirs/queues/s2_trackocc_then_a6.sh`).
- **TrackOcc on all the data ties the main model (27 Oct; `work_dirs/s2-trackocc/`, 12 epochs from a8-trackocc, trunk frozen):**

  | Full val | VPQ | Object PQ 0 / 1 / 2 / 3 s | AP 0 / 1 / 2 / 3 s | ID switches | Found / bloated at 0 s | Off-object FPs per 100 objects, 0 / 3 s |
  |---|---|---|---|---|---|---|
  | S2 + MLN (tube queries) | 6.49 | 8.8 / 6.7 / 5.5 / 4.5 | 31.5 / 23.3 / 18.0 / 14.2 | 47 | 17.1 / 9.7% | 31.1 / 36.3 |
  | S2 + TrackOcc | 6.42 | 8.7 / 6.7 / 5.5 / 4.4 | 32.4 / 24.2 / 18.5 / 14.5 | 59 | 17.2 / 9.7% | 35.2 / 38.8 |

  Per class the VPQ agrees to within 0.25 (car 15.8 against 16.0). The predictions do differ, so the two heads find nearly the same objects in the same forecast. TrackOcc's extra off-object segments lift AP but cost VPQ, so a full-val sweep tries stricter track thresholds on the final checkpoint (`work_dirs/s2-trackocc/thr_sweep.log`: as trained; alive_thr 0.5; born_thr 0.6 with alive_thr 0.5). The 300-sample checks per epoch were 3.4 / 3.6 / 3.6 / 3.5 / 3.5 / 3.6 × 7; S2 + MLN's ended at 3.7.
- **TrackOcc's thresholds do not matter (27 Oct, full val):** as trained (born 0.5, alive 0.4) VPQ 6.4; alive 0.5: 6.4, identical; born 0.6 with alive 0.5: 6.4, with off-object false positives at 0 s down only from 35.2 to 34.3 per 100 objects. The extra false positives come from confident tracks. The tie with S2 + MLN stands. Tube queries and track queries find the same objects in the same forecast (17.2% found, 9.7% bloated at 0 s), so the query design is not what limits VPQ. The limits are the forecast (61.6% of objects lost at 0 s) and the voxel assignment (bloat 9.7%, partial 5.2%).
- **A6, query count (27 Oct, full val, 25% / 6 epochs):** K = 100: VPQ 5.40, AP at 0 s 24.9; K = 200 (A5): 5.56, AP 26.1; K = 400: 5.43, AP 26.5, 227 ID switches. 200 queries stay. The depth runs (3 and 9 layers) follow.
- **Half of all objects are lost before any head runs (27 Oct; `tools/panoptic/forecast_misses.py`, released forecast, full val).**

  | True objects | All, 0 s | Cars, 0 s | Pedestrians, 0 s | All, 3 s |
  |---|---|---|---|---|
  | Coverable (a perfect head finds them) | 38.0% | 53.4% | 13.5% | 23.0% |
  | Near: at most half occupied, but most within 1 voxel of the forecast's occupancy | 27.1% | 17.9% | 38.3% | 30.9% |
  | Absent: nothing near | 22.8% | 23.3% | 31.1% | 34.5% |
  | Occupied, but labelled stuff | 10.1% | 4.1% | 15.9% | 9.9% |
  | Wrong object class | 1.9% | 1.3% | 1.1% | 1.7% |

  - **No grid offset:** shifting the forecast by one voxel along any axis lowers its IoU (51.4 unshifted), so the near misses are imprecise object surfaces.
  - **Object sizes:** visible voxels per object at 0 s are median 23 and p90 130. Cars have p90 140 and pedestrians p99 39; buses have a median of 262, trucks 118. So 128 points cover 90% of objects whole.
- **Five ideas for an end-to-end panoptic world model (27 Oct; details in the session plan `reactive-bubbling-biscuit.md`):**
  1. object anchors that own their points (A9, below);
  2. a sparse-voxel Mask2Former decoder on the forecast (SparseOcc-style, with one-voxel refinement);
  3. per-point instance fields (FIERY on the points: centreness, offset, flow);
  4. box queries in the trunk, with the labels' own ID rule (B3 shows 13.3 with true boxes);
  5. an autoregressive object-centric rollout conditioned on the ego action.

  Ranked 1, 4 (its noisy-box oracle first), 2, 5, 3.
- **A9: object anchors that own their points (27 Oct; `models/panoptic/object_point_head.py`, `configs/panoptic/ablations/a9_object_points.py`, `work_dirs/a9-object-points/`).**
  - **Architecture:** 200 object anchors run through their own copy of the trunk's decoder, initialized from the released weights (`tools/panoptic/convert_obj_decoder.py` → `work_dirs/init/sw-tc-small-objdec.pth`; 52.6M trainable parameters). The trunk stays frozen, so the scene forecast is the released one. This avoids WP5b's drift, which came from training the shared decoder with object losses (its rerun stopped at mIoU 22.5).
  - **Training:** each anchor is one object's tube, Hungarian-matched over the 4 frames on class plus a Chamfer between its points and the object's camera-visible voxels. Its losses after every layer:
    - that Chamfer, both ways, in voxels;
    - a per-point focal loss: the object's class where the point's nearest visible voxel is the object's;
    - class CE.
  - **Inference:** a kept anchor's on-object points become its object's voxels, with its ID in every frame, and voxels the trunk had free are added. `SparseWorldPanoptic` now passes the neck's features (copied before the trunk's decoder regroups them in place), the frames and the camera mask to the head.
  - **Tests:** matching, the Chamfer moving points onto their object, constant loss keys, one ID per object over time with an added voxel and a dropped duplicate. 55 pass.
  - **Smoke test on real samples:** 18 losses, all finite; 5.2 GB; with every anchor kept, 187 IDs and 5752 added voxels on one val sample.
  - **Run:** started 27 Oct, 25% of the data for 6 epochs beside the A6 runs (`MASTER_PORT=29514`), at 1.6 s per step. Compare with A5 (5.6), and run `forecast_misses.py` on its predictions against the released 38.0% coverable at 0 s.
- **A9 with learned starts found almost nothing after epoch 1 (27 Oct):**
  - **The scores:** 300-sample VPQ 0.0 at point_thr 0.5. The class head is confident (32 anchors per sample above 0.5), but no point reached 0.5 on its anchor's class: the maximum was about 0.3. Lower thresholds don't help: at 0.25 / 0.2 / 0.15 it finds 0.2 / 0.1 / 0.2% of objects at 0 s, with 51 / 89 / 123 off-object false positives per 100 objects.
  - **Why:** the matched anchors began metres from their objects. The Chamfer per pair was 25.6 voxels early, 10.7 at the end of epoch 1 and 8.5 in epoch 2. So few points were positives, and the focal-trained point classifier stayed low.
  - **The change:** two-stage starts (`proposals=True` in `ObjectPointHead`, as in Deformable DETR and DINO; `configs/panoptic/ablations/a9_object_points_2s.py`). 150 anchors start at the centroid of the trunk's 0 s object points (from the trunk anchors with the most), with their final features through a zero-initialized projection; 50 keep learned starts.
  - **The runs:** the learned-start run stops after its epoch 2 checkpoint (kept, `work_dirs/a9-object-points/`). The two-stage run (`work_dirs/a9-object-points-2s/`, `MASTER_PORT=29515`) starts right after. Tests: 56 pass.
- **A9, two-stage, epoch 1 (27 Oct, 300 samples): better than learned starts, still far behind A5.**

  | Point threshold | Object PQ at 0 s | AP at 0 s | Found / unclaimed / split at 0 s | Off-object FPs per 100 objects |
  |---|---|---|---|---|
  | 0.5 | 0.1 | 1.2 | 0.1 / 28.9 / 0.1% | 4.1 |
  | 0.3 | 0.2 | 7.4 | 0.7 / 20.1 / 9.1% | 61.7 |
  | 0.2 | 0.2 | 8.0 | 0.6 / 16.7 / 15.2% | 130.9 |

  - **Comparison:** learned starts reached AP 2.0 at most; A5 after one epoch had object PQ 4.4.
  - **Losses at the end of epoch 1, two-stage against learned:** Chamfer 8.6 against 10.6 voxels, class 1.86 against 2.09.
  - **Why learned starts barely move:** the decoder detaches the points between layers, so an anchor's start position gets no gradient through its points.
  - **No bug found:** voxel conventions, targets and class channels match the tube head's.
  - **Likely cause, the budget:** A9 has to generate geometry, while A5 only classifies the trunk's points. Six epochs at 25% is about 14k steps.
  - **Next:** threshold sweeps after epochs 2 and 3 (`work_dirs/a9-object-points-2s/sweep_e*.log`) show the trend.
- **Idea 4 (box queries) is ruled out by its oracle (27 Oct; `baselines.py b3 --noise`, first 2000 val samples, released forecast, `work_dirs/baselines/b3_noise.log`).** B3 applies the labels' own rule with the true 0 s boxes at constant velocity. With detector-like errors:

  | Box errors | VPQ |
  |---|---|
  | none (B3) | 13.3 |
  | good: centre 0.25 m, yaw 0.1 rad, size 5%, 20% missed, velocity 0.5 m/s | 6.6 |
  | typical camera-only: 0.5 m, 0.3 rad, 10%, 40% missed, 1.0 m/s | 2.9 |
  | weak: 1.0 m, 0.5 rad, 20%, 50% missed, 1.5 m/s | 1.3 |
  | centre 0.5 m only | 8.8 |
  | 40% missed only | 8.7 |
  | velocity 1.0 m/s only | 7.6 |

  Only boxes better than a typical camera detector match the main model (6.5), and there are no false-positive boxes in this test, so real detectors would do worse. The rule is precise, but it turns every box error into whole-object misses.
- **A9, two-stage, epoch 2 (300 samples, point_thr 0.3):** found 1.7% at 0 s (epoch 1: 0.7%), AP 10.6 (7.4), object PQ 0.6 (0.2); A5 at epoch 2 had object PQ 4.2. Improving, but far too slowly for 6 epochs at 25%.
- **A6, decoder depth (27 Oct, full val, 25% / 6 epochs):** 3 layers VPQ 5.35; 6 layers (A5) 5.56; 9 layers 5.61. With the query counts (100: 5.40, 200: 5.56, 400: 5.43), A5's 200 queries and 6 layers stay; neither size nor depth limits the tube head.
- **A9, two-stage, per epoch (300 samples, point_thr 0.3):**

  | Epoch | Found at 0 s | AP at 0 s | Object PQ at 0 s | VPQ |
  |---|---|---|---|---|
  | 1 | 0.7% | 7.4 | 0.2 | 0.2 |
  | 2 | 1.7% | 10.6 | 0.6 | 0.4 |
  | 3 | 1.9% | 13.5 | 1.1 | 0.7 |

  A5 at the same epochs had object PQ 4.4 / 4.2 / 5.0 and VPQ 2.8 / 3.0 / 3.3. Steady gains, but far behind at this budget. The run ends after epoch 6 (27 Oct evening).
- **Next steps, decided 27 Oct: both.**
  - **A9 on all the data:** `configs/panoptic/sw-tc-pano-s2-objpoints.py`, `work_dirs/s2-objpoints/`. 12 epochs from `a9-object-points-2s/epoch_6.pth`, queued for when the 25% run ends; point_thr 0.3, as for A9 two-stage from epoch 4 on.
  - **Idea 2, step 1, a learned voxel decoder (`models/panoptic/voxel_refiner.py`, `VoxelRefiner`):**
    - **Input:** the frozen trunk's final points of each frame, per voxel: mean class probabilities, log point count and projected anchor features. The heights are folded into channels (FlashOcc).
    - **Network:** a 2D U-Net over the 200 × 200 BEV grid (4M parameters) predicts per voxel an occupancy logit (BCE) and 17 class logits (CE on occupied voxels, square-rooted ENet weights from training labels), on camera-visible voxels.
    - **Inference:** it post-processes any head's panoptic output. Voxels it calls free are dropped, which also removes the head's bloat. Voxels it calls occupied are added; an added object voxel takes a neighbouring ID and that ID's class. `sem_pred_trunk` keeps the trunk's own forecast at the same voxels.
    - **Model wiring:** `SparseWorldPanoptic(voxel_refiner=..., freeze_instance_head=True)` trains the refiner alone on a finished model.
    - **Run:** `configs/panoptic/ablations/r1_voxel_refiner.py` (`work_dirs/r1-voxel-refiner/`): the main model S2 + MLN frozen, 25% of the data, 6 epochs, lr 2e-4, 0.8 s per step beside A9.
    - **What it decides:** whether the refined semantics beat the trunk's (the watchdog's merged against trunk mIoU), the forecast-miss split (38.0% coverable at 0 s), and VPQ against 6.49.
    - **Tests:** 3 new; all 55 in `tests/` pass.
  - **Step 2, if step 1 recovers objects:** Mask2Former masks over the refiner's voxel features.
- **The voxel refiner lifts the forecast after one epoch (27 Oct, `work_dirs/r1-voxel-refiner/`, 300 samples).**

  | 300 samples | mIoU 0 / 1 / 2 / 3 s | IoU 0 / 1 / 2 / 3 s | Stuff PQ 0 s | Object PQ 0 s | VPQ |
  |---|---|---|---|---|---|
  | Trunk / S2 + MLN (epoch 12) | 27.0 / 23.8 / 21.6 / 19.8 | 48.6 / 47.7 / 46.6 / 45.2 | 21.3 | 5.4 | 3.7 |
  | + refiner, epoch 1 of 6 | 30.6 / 27.6 / 25.1 / 23.1 | 65.0 / 64.2 / 63.2 / 61.9 | 31.9 | 6.0 | 4.1 |

  - **Independent check:** IoU computed directly from the model's output and the labels (camera mask, frame 0, 12 val samples): trunk 56.2, refined 69.1, with 221,901 against 231,281 predicted visible voxels (264,822 true). So the refiner places voxels better rather than predicting more of them.
  - **No leak:** its inputs are only the trunk's outputs.
  - **Why it matters:** the trunk's decoding thresholds each point's class scores at 0.5 (then pads), which discards correct points and keeps wrong ones. A learned decoder over all the points' probabilities, density and features recovers most of the one-voxel misses. That alone would beat the released model's forecast by a wide margin (+3.6 mIoU, +16 IoU), apart from the panoptic gains.
  - **To confirm:** full val after epoch 6, the forecast-miss split on its predictions, and the gain at 1–3 s (+3.3 to +3.8 mIoU on the 300 samples).
- **The voxel refiner over its 6 epochs (27 Oct, 300 samples; the trunk's own: mIoU 27.0 / 23.8 / 21.6 / 19.8, IoU 48.6 / 47.7 / 46.6 / 45.2; S2 + MLN: object PQ 5.4 at 0 s, stuff PQ 21.3, VPQ 3.7):**

  | Epoch | mIoU 0 / 1 / 2 / 3 s | IoU 0 / 1 / 2 / 3 s | Object PQ 0 / 1 / 2 / 3 s | Stuff PQ 0 s | VPQ |
  |---|---|---|---|---|---|
  | 1 | 30.6 / 27.6 / 25.1 / 23.1 | 65.0 / 64.2 / 63.2 / 61.9 | 6.0 / 4.0 / 3.2 / 2.9 | 31.9 | 4.1 |
  | 2 | 31.8 / 28.6 / 25.9 / 23.8 | 66.1 / 65.2 / 64.1 / 62.6 | 7.1 / 4.6 / 3.6 / 3.2 | 32.8 | 4.7 |
  | 3 | 32.1 / 28.8 / 26.3 / 24.2 | 66.5 / 65.6 / 64.5 / 63.0 | 7.2 / 5.0 / 3.8 / 3.5 | 33.5 | 4.9 |
  | 4 | 32.8 / 29.4 / 26.6 / 24.4 | 66.8 / 65.8 / 64.6 / 63.0 | 8.0 / 5.6 / 4.7 / 4.1 | 33.3 | 5.7 |
  | 5 | 32.9 / 29.3 / 26.6 / 24.4 | 66.8 / 65.9 / 64.7 / 63.0 | 8.3 / 5.7 / 4.5 / 3.6 | 33.5 | 5.6 |
  | 6 | 32.9 / 29.4 / 26.7 / 24.5 | 67.2 / 66.2 / 65.0 / 63.1 | 8.3 / 5.6 / 4.4 / 3.6 | 34.1 | 5.6 |

  - **Gains over the trunk and main model at epoch 6:** +5.9 / +5.6 / +5.1 / +4.7 mIoU, about +18.5 IoU at every horizon, +12.8 stuff PQ, object PQ +2.9 at 0 s, and VPQ 5.6 against 3.7 (+51% on these samples). It plateaued from epoch 4.
  - **Full val:** `val.py` was killed for RAM (exit 137, beside A9's full-val `val.py` and the all-data A9 run), so it is scored with `infer_sweep.py --miou` (`work_dirs/r1-voxel-refiner/fullval_sweep.log`).
  - **`infer_sweep.py --miou` (27 Oct):** streaming mIoU and IoU per horizon for the panoptic output and the trunk, so full-val scores no longer need `val.py`'s stored predictions.
- **The voxel refiner on full val: VPQ 8.2 as trained, 9.1 with the tuned options, the best model so far (28 Oct; `work_dirs/r1-voxel-refiner/fullval_sweep.log` and `fullval_tuned.log`, `infer_sweep.py --miou`).**

  | Full val | VPQ | Object PQ 0 / 1 / 2 / 3 s | AP 0 / 1 / 2 / 3 s | Stuff PQ 0 s | mIoU 0 / 1 / 2 / 3 s | IoU 0 / 1 / 2 / 3 s | ID switches |
  |---|---|---|---|---|---|---|---|
  | S2 + MLN (main model) | 6.49 | 8.8 / 6.7 / 5.5 / 4.5 | 31.5 / 23.3 / 18.0 / 14.2 | 26.1 | 31.2 / 27.8 / 25.3 / 23.1 (the trunk's) | about 51 at 0 s | 47 |
  | + voxel refiner (25%, 6 epochs) | 8.2 | 11.2 / 8.5 / 6.8 / 5.4 | 33.7 / 25.4 / 19.7 / 16.0 | 37.3 | 35.7 / 32.1 / 29.5 / 27.1 | 69.2 / 68.1 / 66.9 / 65.2 | 99 |
  | + voxel refiner, tuned options (occ_thr 0.4, fill_iters 3, fill_kept) | 9.1 | 12.3 / 9.5 / 7.8 / 6.2 | 35.8 / 28.0 / 21.9 / 18.2 | 37.6 | 36.0 / 32.5 / 29.8 / 27.3 | 68.6 / 67.5 / 66.2 / 64.4 | 156 |
  | Voxel-mask head (v1) on the 25% refiner's voxels | 9.2 | 12.3 / 9.7 / 7.8 / 6.4 | 38.8 / 31.2 / 25.1 / 20.6 | 37.7 | 36.1 / 32.5 / 29.8 / 27.4 | 68.6 / 67.5 / 66.2 / 64.4 | 315 |
  | + voxel refiner on all the data, tuned options | 9.7 | 13.1 / 10.2 / 8.3 / 6.7 | 36.5 / 28.4 / 22.4 / 18.3 | 38.3 | 36.5 / 32.8 / 30.0 / 27.5 | 68.9 / 67.7 / 66.3 / 64.3 | 185 |
  | + voxel refiner on all the data, + `fill_same_class` + `trim_stuff` | **10.2** | 13.6 / 10.6 / 8.7 / 7.1 | 36.3 / 28.3 / 22.3 / 18.5 | 38.3 | 36.6 / 32.9 / 30.1 / 27.6 | 68.9 / 67.7 / 66.3 / 64.3 | 184 |

  - **Objects at 0 s:** found 20.1% (17.1%), bloated 5.1% (9.7%), partial 5.5% (5.0%), unclaimed 9.1% (1.8%), split 2.6% (2.5%); off-object false positives 24.5 (31.1) per 100 objects.
  - **With the tuned options:** found 21.5%, bloated 9.6%, partial 5.2%, unclaimed 4.6%, split 2.7%; false positives on / off objects 12.9 / 29.6 per 100 objects. Growing IDs over three voxels halves the unclaimed objects but brings the bloat back to the main model's level; IoU drops 0.6 at 0 s, mIoU rises 0.3. Bloat is now the largest loss after the forecast itself, which is what masks on the refined voxels (step 2) target.
  - **What the refiner does:** it nearly halves the bloat (it drops the head's voxels it calls free) and adds coverage.
  - **What it leaves:** its added object voxels get an ID only from a claimed neighbour within one voxel, so 9.1% of the objects are covered but unclaimed.
  - **Next:** ID growth over several voxels (`fill_iters`, `fill_kept`; the sweep's per-setting `refine` options) and the occupancy threshold, on 1000 samples (`work_dirs/r1-voxel-refiner/fill_sweep.log`). Then the refiner on all the data, and step 2 (masks on the refined voxels).
- **The refiner's inference options (28 Oct; first 1000 val samples, harder than the rest: VPQ 5.5 there as trained, against 8.2 on full val; `work_dirs/r1-voxel-refiner/fill_sweep.log`):**

  | Setting | VPQ | Object PQ 0 s | Found / bloated / unclaimed at 0 s | mIoU 0 s | IoU 0 s |
  |---|---|---|---|---|---|
  | as trained (occ_thr 0.5, fill_iters 1) | 5.5 | 8.6 | 11.2 / 4.7 / 7.9% | 36.1 | 71.5 |
  | fill_iters 3 | 5.7 | 8.8 | 11.3 / 5.7 / 5.6% | 36.0 | 71.5 |
  | fill_iters 3, fill_kept | 5.9 | 9.1 | 11.5 / 6.7 / 3.2% | 36.0 | 71.5 |
  | fill_iters 8, fill_kept | 5.9 | 9.0 | 11.4 / 7.3 / 2.0% | 35.8 | 71.5 |
  | occ_thr 0.4 | 6.0 | 9.1 | 11.7 / 6.8 / 9.0% | 36.7 | 71.2 |
  | occ_thr 0.6 | 4.9 | 7.7 | 10.3 / 3.2 / 6.8% | 35.0 | 71.2 |

  - **ID growth:** it claims most of the unclaimed objects, at the cost of some bloat.
  - **Threshold:** a lower occupancy threshold covers more.
  - **Next:** the two combined (`combo_sweep.log`); the best setting then goes to full val. These options are tuned on val samples, as the heads' thresholds were.
- **Combined refiner options (28 Oct, the same 1000 samples; `combo_sweep.log`):**
  - occ_thr 0.4 with fill_iters 3 and fill_kept: VPQ 6.4 (as trained: 5.5), object PQ 9.5 at 0 s, IoU 71.2, found / bloated / unclaimed 11.9 / 9.4 / 3.9%.
  - occ_thr 0.35, same fill: 6.4.
  - occ_thr 0.3, same fill: 6.5, but IoU 70.2 and 13.1% bloated.
  - occ_thr 0.4 with fill_iters 2: 6.3.

  The first is now the refiner's default (`r1_voxel_refiner.py`). On full val it gives VPQ 9.1 (as trained: 8.2; table above).
  - **`trim_stuff`:** an ID voxel the refiner calls stuff loses its ID. On the 1000 samples (`trim_sweep.log`): VPQ 6.4 → 6.5, object PQ 9.5 / 6.4 / 5.0 / 3.8 → 9.8 / 6.6 / 5.2 / 3.7, AP 25.3 → 25.1 at 0 s, bloated 9.4 → 9.0% and off-object false positives 26.5 → 24.8 per 100 objects at 0 s; mIoU and IoU unchanged. A small gain; the default is set after the same-class sweep, which also tests the two together.
  - **`fill_same_class` (28 Oct):** growth takes the largest neighbouring ID whatever its class, so a pedestrian voxel beside a car joins the car. With this option an ID grows only into voxels of its own refined class (a new test). On the same 1000 samples (`same_class_sweep.log`):

    | Options on top of the tuned ones | VPQ | Object PQ 0 / 1 / 2 / 3 s | Bloated at 0 s | Off-object false positives |
    |---|---|---|---|---|
    | none | 6.4 | 9.5 / 6.4 / 5.0 / 3.8 | 9.4% | 26.5 |
    | `trim_stuff` | 6.5 | 9.8 / 6.6 / 5.2 / 3.7 | 9.0% | 24.8 |
    | `fill_same_class` | 6.5 | 9.7 / 6.7 / 5.1 / 3.9 | 9.4% | 26.4 |
    | both | **6.7** | 10.0 / 6.8 / 5.3 / 3.8 | 9.0% | 24.7 |

    Both are now the refiner's defaults (`r1_voxel_refiner.py`, so also the all-data refiner's from its epoch 4; its epoch 3 is rescored with them in `s2-refiner/watch_epoch_3_newopts.log`). They do not touch the voxel-mask head's path (`refine_occupancy` assigns no IDs). Their full-val score comes with the all-data refiner's (`work_dirs/queues/night_fullval.sh`).
- **The refiner's gain does not depend on the head (28 Oct, full val; `on_trackocc.log`, `configs/panoptic/ablations/r1_on_trackocc.py`, combined checkpoint `work_dirs/init/s2-trackocc-r1.pth`):**
  - **Scores:** on TrackOcc (all data, VPQ 6.42), the same refiner gives VPQ 8.2: object PQ 11.2 / 8.5 / 6.9 / 5.4, AP 34.8 / 25.7 / 20.2 / 16.2, 153 ID switches. That is the same as on S2 + MLN (6.49 → 8.2).
  - **Why head-independent:** the refiner was trained on the frozen trunk, with no head in its loss.
- **The refiner on all the data (28 Oct):** `configs/panoptic/sw-tc-pano-s2-refiner.py`, `work_dirs/s2-refiner/`. 6 epochs continued from the 25% run's epoch 6, about 14 h.
  - **Full val, epoch 6 (29 Oct, `s2-refiner/fullval.log`): VPQ 10.2, the best model** (table above). All the data adds 0.6 over 25% with the same options (9.1 → 9.7), and `fill_same_class` with `trim_stuff` another 0.5. At 0 s: found 22.5%, bloated 9.6%, partial 5.0%, unclaimed 5.8%, split 2.5%; false positives on / off 12.3 / 27.4 per 100 objects.
  - **300 samples, epochs 5 and 6:** VPQ 7.4 and 7.6.
  - **Epoch 1, 300 samples:** VPQ 6.5, object PQ 9.1 / 6.8 / 5.4 / 4.3, stuff PQ 34.4, mIoU 33.2 / 29.9 / 27.3 / 24.9, IoU 66.5 / 65.5 / 64.2 / 62.3. Its evaluations use the tuned options (the config inherits `r1_voxel_refiner.py`), while the 25% run's per-epoch scores used the options as trained (epoch 6: VPQ 5.6, object PQ 8.3 at 0 s, mIoU 32.9 at 0 s, IoU 67.2), so the two curves are not directly comparable.
  - **Reference with the tuned options (`r1-voxel-refiner/watch_epoch_6_tuned.log`):** the 25% run's epoch 6 scores VPQ 6.7, object PQ 9.5 / 6.9 / 5.6 / 4.5, stuff PQ 34.4, mIoU 33.4 at 0 s, IoU 66.9 on the 300 samples.
  - **Epoch 2:** VPQ 6.5, object PQ 9.5 / 6.7 / 5.2 / 4.3, mIoU 33.5 at 0 s, IoU 67.8. So after two of six epochs, all the data has not yet beaten 25% (IoU +0.9, VPQ −0.2).
  - **Epoch 3:** VPQ 7.2, object PQ 10.1 / 7.5 / 5.9 / 4.8, stuff PQ 35.4, mIoU 33.9 / 30.2 / 27.5 / 25.1, IoU 66.6 at 0 s: now ahead of the 25% run (6.7) on every panoptic number.
  - **Epoch 3 with the new options (`fill_same_class`, `trim_stuff`):** VPQ 7.4, object PQ 10.3 / 7.8 / 6.0 / 5.0, mIoU 34.1 at 0 s; the reference for epochs 4–6, which the watchdog scores with them.
  - **Epoch 4:** the watchdog's score failed (cuDNN could not initialise: GPU 0 was full while v1's epoch-3 score ran there). Failed epochs of both runs are now rescored on GPU 2 by `work_dirs/queues/fallback_evals.sh` and appended to `watch.log` as "(rerun on GPU 2)".
  - **Epoch 4 (rerun on GPU 2):** VPQ 7.5, object PQ 10.5 / 7.8 / 6.2 / 5.1, stuff PQ 35.1, mIoU 34.1 at 0 s, IoU 67.2 (epoch 3 with the same options: 7.4).
- **What the refiner leaves to a head (29 Oct; the 25% refiner's tuned output over full val, `r1-voxel-refiner/preds`, `misses.log`, `ub.log`, `b3.log`):**

  | Full val | Released trunk | 25% refiner | All-data refiner (best model, 30 Oct) |
  |---|---|---|---|
  | Objects coverable at 0 / 1 / 2 / 3 s | 38.0 / – / – / 23.0% | 49.3 / 41.3 / 36.2 / 31.9% | 51.4 / 43.3 / 37.9 / 33.5% |
  | Near miss / absent / labelled stuff / wrong class at 0 s | 27.1 / 22.8 / 10.1 / 1.9% | 18.1 / 10.3 / 18.3 / 4.1% | 16.7 / 9.5 / 18.7 / 3.8% |
  | Cars / pedestrians coverable at 0 s | 53.4 / 13.5% | 67.6 / 20.0% | 69.2 / 22.1% |
  | Perfect head (ub): VPQ | 24.7 | **30.6** (PQ_th 37.3 / 31.6 / 27.6 / 24.2) | **32.5** (PQ_th 39.4 / 33.6 / 29.4 / 25.8) |
  | True boxes at constant velocity (b3): VPQ | 13.3 | 19.7 | 21.3 |

  - **The head is now the larger gap:** the best model reaches 10.2 of a 30.6 ceiling on the 25% refiner's voxels (32.5 on the all-data refiner's own voxels, measured 30 Oct). At 0 s the head finds 21.5–22.5% of the objects while 49.3% are coverable; bloat (9.6%) is its largest loss.
  - **The refiner's object semantics are the forecast's largest loss:** it covers 21.5 points more of the objects than the trunk (near and absent fall from 49.9% to 28.4%), but labels 40% of them as stuff (the stuff bucket rises from 10.1% to 18.3%). Pedestrians stay forecast-limited (20.0% coverable).
- **Where the head loses the objects on the refined voxels (29 Oct; `error_breakdown.py` on the 25% refiner's saved full-val output):**

  | 0 s | Forecast misses | Found | Bloated | Merged | Partial | Unclaimed | Split |
  |---|---|---|---|---|---|---|---|
  | All objects | 50.7% | 21.5% | 9.6% | 5.7% | 5.2% | 4.6% | 2.7% |
  | Cars | 32.4% | 38.8% | 9.4% | 4.0% | 6.4% | 6.9% | 2.0% |
  | Pedestrians | 80.0% | 2.4% | 6.8% | 5.5% | 1.4% | 3.0% | 0.9% |
  | Barriers | 41.9% | 14.7% | 12.5% | 11.7% | 7.7% | 3.4% | 8.1% |

  - **For cars the head now loses (28.7%) about as many objects as it finds (38.8%);** pedestrians are lost to the forecast (80%).
  - **Bloat is the objects' shells, not merging (one-off `bloat_parts.py`, visible voxels):** the rest of a bloated object's ID is 67% free in the labels, 18% stuff and 15% other objects (cars 67 / 21 / 12%). The ID is 2.5 times the object (cars 2.35), median IoU 0.29 (15% above 0.4). The predicted objects are too thick where the labels see only their visible surface, so offsets to object centres would not remove it.
  - **The refiner's object semantics (one-off `stuff_confusion.py`):** of the occupied object voxels, cars and buses get their class 87% and 86%, but pedestrians 51% (manmade 19%, sidewalk 13%), cones 50%, bicycles 45% and motorcycles 46%. Of the objects covered but labelled stuff, the majority class is manmade for 48% of the pedestrians and 43% of the barriers.
- **Two follow-ups (29 Oct):**
  - **IDs only on confident voxels (`id_occ_thr`, a new refiner option and test):** object voxels without an ID cost nothing in PQ (`panoptic_metrics.py`: they belong to no predicted segment), so a voxel whose refined occupancy probability is below the threshold keeps its class but loses its ID. mIoU and IoU do not change. Swept for the best model on the first 1000 val samples (`s2-refiner/idthr_sweep.log`: 0.5 to 0.8). **It does not help, so the default stays off:**

    | `id_occ_thr` | off | 0.5 | 0.6 | 0.7 | 0.8 |
    |---|---|---|---|---|---|
    | VPQ | **7.2** | 7.0 | 6.2 | 5.3 | 4.1 |
    | Bloated / unclaimed at 0 s | 9.7 / 5.4% | 7.0 / 8.7% | 5.2 / 12.5% | 3.6 / 16.9% | 2.5 / 22.3% |
    | Found at 0 s | 13.0% | 12.7% | 11.8% | 10.5% | 8.6% |

    Bloat falls, but the unclaimed objects rise faster: the refiner is as unsure of a true object's own voxels as of the shell around it, so its confidence cannot pick out the shell.
  - **r2: the refiner with Lovasz-softmax (`configs/panoptic/ablations/r2_refiner_lovasz.py`, `work_dirs/r2-refiner-lovasz/`):** r1 with `lovasz_weight` 1 (new `lovasz_softmax`; 2 new tests: it equals 1 − IoU per class on hard predictions, and it trains), for the small objects' semantics. 25% / 6 epochs from S2 + MLN as r1, but on GPUs 1 and 2 (batch 2 against 3): three other users' jobs (18 GB) hold GPU 0. `train_watch.sh` now takes `GPUS` and `WATCH_GPU`. Started 29 Oct 05:50, 0.64 s per step, about 4.5 h. Epochs 1-5 on the watchdog's 300 samples (with the new options): VPQ 4.4 / 6.0 / 6.1 / 6.0 / 6.7, mIoU at 0 s 31.5 / 32.4 / 32.7 / 32.8 / 33.3; r1 at epoch 6 with the same options: 6.9. **Epoch 6: VPQ 6.8, mIoU 33.3 at 0 s (r1: 6.9, 33.5), so Lovasz does not help.** Per class at 0 s (IoU, merged output) it gains on cones (+2.0) and construction vehicles (+1.0) and loses on barriers (-1.3), buses (-1.0) and pedestrians (-0.9): reweighting the same inputs moves errors between classes. Its full-val score comes from the watchdog's `eval_run.sh` (val.py on GPU 2).
    - **Full val (29 Oct, `infer_sweep.py`, the new options; `r2-refiner-lovasz/fullval.log`): VPQ 9.6 against r1's 9.5**, object PQ 12.8 / 9.9 / 8.4 / 6.6 (r1 12.8 / 9.9 / 8.2 / 6.5), stuff PQ 37.0 (37.7), mIoU 35.9 / 32.3 / 29.7 / 27.2 at 0-3 s (36.2 / 32.6 / 29.9 / 27.4), IoU 68.7 at 0 s (68.6); found / bloated at 0 s 21.8 / 8.5% (21.9 / 9.1%). Within noise of r1, as the 300-sample scores showed.
- **What a real head could reach on the refined voxels (29 Oct; full val, the 25% refiner's saved output, CPU; `baselines.py ub` with three new options and a test: `--shell R`, `--fp-segments`, `--relabel`; `r1-voxel-refiner/ub_variants.log`, `ub_relabel.log`):** the ub ceiling (30.6) also leaves every false-positive thing voxel without an ID, which no head can do: the `id_occ_thr` sweep shows the refiner's own confidence cannot pick them out. The oracle ladder on the same voxels:

  | Oracle on the 25% refiner's voxels | VPQ | Object PQ at 0 / 3 s | All-data refiner: VPQ (30 Oct) |
  |---|---|---|---|
  | The real head (tuned options) | 9.1 | 12.3 / 6.2 | 10.2 |
  | Perfect grouping of every thing voxel: shells within 1 voxel join the nearest object, the rest are segments | **14.4** | 17.7 / 11.2 | **16.0** |
  | The same with shells within 3 voxels | 13.5 | 17.2 / 10.1 | – |
  | Perfect grouping, shells within 1 voxel, hallucinations without an ID | 19.6 | 24.2 / 15.3 | 21.4 |
  | Perfect grouping, every false-positive voxel without an ID (ub) | 30.6 | 37.3 / 24.2 | 32.5 |
  | Perfect grouping and perfect object classes, shells and hallucinations kept | **31.8** | 34.4 / 29.5 | **34.5** |
  | Perfect grouping and classes, no false-positive voxels (ub `--relabel`) | 54.2 | 60.2 / 49.0 | 57.1 |

  - **A head that only groups the refined voxels can gain at most about 5 points (9.1 to 14.4).** The rest of the gap to 30.6 is the forecast's false-positive thing voxels: the 1-voxel shell around true objects alone costs 11 points (30.6 to 19.6). So bloat is the forecast's surface precision, which the head cannot see, and a better grouping head (v1, a BEV Mask2Former) is capped near 14.
  - **Object semantics are the largest lever:** with every forecast voxel on a true object given that object's class, the same realistic head reaches 31.8 instead of 14.4, and 0 s object PQ doubles. The refiner sets almost all classes (`refine_frame`: voxels without an ID take its class, and with `trim_stuff` its stuff verdict overrides the head's), and it labels 18.3% of all objects at 0 s as stuff and 4.1% as the wrong thing class, with pedestrians, cones and bikes right only about half the time.
  - **Per class (VPQ; `work_dirs/baselines/r1_real`, `ub_r1_shell_fp`, `ub_r1_shell_fp_relabel`):**

    | Class | Real head | Perfect grouping, refined classes | Perfect grouping and classes |
    |---|---|---|---|
    | Barrier | 9.3 | 31.1 | 49.6 |
    | Bicycle | 5.6 | 9.2 | 40.1 |
    | Bus | 17.6 | 14.7 | 19.0 |
    | Car | 20.7 | 26.0 | 36.2 |
    | Construction vehicle | 6.6 | 6.8 | 24.9 |
    | Motorcycle | 4.2 | 7.3 | 27.8 |
    | Pedestrian | 1.0 | 5.2 | 21.0 |
    | Traffic cone | 4.9 | 11.3 | 40.9 |
    | Trailer | 8.2 | 18.5 | 31.6 |
    | Truck | 12.9 | 13.8 | 26.5 |

    The classes limit the small and rare objects most: bicycles, cones, motorcycles, pedestrians and construction vehicles gain 3 to 4 times their VPQ from perfect classes, cars 40%. Barriers are the exception, where the head loses most (9.3 against 31.1 with perfect grouping: rows of barriers merge and split). For buses, the real head beats the grouping oracle, whose false-positive segments and shells cost large objects more.
- **r3: the refiner reads the images (29 Oct; `VoxelRefiner(image_dims)`, `configs/panoptic/ablations/r3_refiner_image.py`, `work_dirs/r3-refiner-image/`):** the refiner's only fine-grained input was the trunk's per-point class probabilities; its anchor features are shared by all 128 points of an anchor, and 87% of the points in anchors that touch an object belong to something else. Now every voxel centre of every frame is moved into the current ego frame (`fut2cur`), projected into the current frame's 6 cameras as the trunk projects its sampling points, and samples FPN level 0 (stride 4, 64 x 176 per camera) reduced to 16 channels, averaged over the cameras that see it. The heights are folded into channels as for the other inputs, plus the frame's time as one channel, since only at 0 s do moving objects stand where the images show them. The trunk stays frozen; only the projection and the refiner learn. Otherwise r1 (25%, 6 epochs from S2 + MLN), on GPUs 1 and 2 as r2. 2 new tests (11 refiner tests): the projection picks the camera half that sees a voxel, nothing behind the camera, `fut2cur` moves a future frame's voxel, and the image features train.
  - **Smoke test (GPU 1 beside r2, 57 steps):** finite losses, 4.9 GB (r2 4.6), 1.1 s per step while sharing the GPU; inference runs through `quick_eval.py`. `pc_range` is a plain attribute, not a buffer: mmcv's checkpoints save non-persistent buffers too, and `quick_eval.py` loads strictly.
  - **Queued (`work_dirs/queues/r3_refiner_image.sh`):** starts on GPUs 1 and 2 when r2's training ends (about 09:35), epoch scores on GPU 1 while r2's final full-val evaluation runs on GPU 2. Started 29 Oct 09:31, 0.72 s per step (r2 0.64-0.67), 4.9 GB; ended 13:20.
  - **Epochs 1-6 (300 samples, new options):** VPQ 4.2 / 5.8 / 6.3 / 6.6 / 6.9 / **7.1**, mIoU at 0 s 28.1 / 31.6 / 32.8 / 33.5 / 33.9 / 34.0 (r1 at epoch 6: 6.9, 33.5; r2: 6.8, 33.3). Still rising at the end, unlike r1. IoU at 0 s per class against r1: construction vehicles 10.1 to 12.9, motorcycles 28.3 to 30.9, pedestrians 17.5 to 18.7, cones 19.4 to 20.3; bicycles 35.0 to 34.4, buses 33.4 to 32.8, barriers and cars level. A small gain, not the jump in object classes the oracle allows; full val decides (`work_dirs/queues/r123_fullval.sh`: r3 and r1 with the new options, then r2, all with `infer_sweep.py --breakdown --miou`; then `r13_semantics.sh` on CPU: the class confusion of occupied object voxels and the forecast-miss split for r1 and r3).
- **r4: the refiner also sees how each voxel looks from the last 8 frames (29 Oct; `VoxelRefiner(image_frames)`, `configs/panoptic/ablations/r4_refiner_image_frames.py`, `work_dirs/r4-refiner-image-frames/`):** the other large lever of the oracle ladder is the 1-voxel shell of false-positive object voxels around true objects (11 VPQ with perfect grouping), which the refiner's confidence cannot pick out (`id_occ_thr`) and one view cannot either: a voxel just in front of a surface projects onto the surface. The 7 earlier frames' views (the trunk's 2 s of sweeps) are projected from the current ego frame too (`compose_lidar2img` uses the current ego pose with the past camera pose), so a static surface looks alike from every earlier camera position while the free space in front of it lands on different things. r3 plus, per voxel and channel, the standard deviation of the projected image features over the 48 views that see it, and the share of views that see it ((2 x 16 + 1) x 16 channels more); without gradients (8 times the samples), centred on the current frame's mean, since E[x^2] - E[x]^2 cancels in float32. 1 new test (12 refiner tests).
  - **Smoke test (GPU 1 beside a full-val run, 57 steps):** 1.12 s per step (r3's smoke 1.14), 5.1 GB (r3 4.9): the 8 frames cost almost nothing.
  - **Launched 29 Oct 13:40 (`work_dirs/queues/r4_refiner_image_frames.sh`):** GPUs 1 and 2 beside the full-val runs of r1-r3, epoch scores on GPU 1, then full val with `infer_sweep.py` (with `--save-dir`). `train_watch.sh` gained `FINAL_EVAL=0`, which skips its final val.py.
  - **Epochs 1-6, 300 samples: VPQ 3.9 / 5.3 / 5.9 / 6.4 / 6.5 / 6.7, behind r3 (4.2 / 5.8 / 6.3 / 6.6 / 6.9 / 7.1) and r1 (6.9) at every epoch.** Epoch 6: object PQ 9.5 / 7.1 / 5.5 / 4.4, stuff PQ 34.2, mIoU 33.6 at 0 s, IoU 66.7 at 0 s (r3 66.9). The earlier views do not tell the shell apart either; full val (`fullval.log`, about 23:00) is for the record.
  - **Full val (`fullval.log`, 30 Oct): VPQ 9.6**, object PQ 12.9 / 9.9 / 8.2 / 6.6, AP 35.9 at 0 s, stuff PQ 37.4, mIoU 36.4 / 27.4 at 0 / 3 s, IoU 68.9 / 64.9, found / bloated 21.9 / 9.4% at 0 s: level with r1 and r3 (9.5) within noise, and bloat unchanged (r3 9.6%). **Negative result.**
- **r3 against r1 on full val, both with the new options (29 Oct; `infer_sweep.py --breakdown --miou`, `r1-voxel-refiner/fullval_newopts.log`, `r3-refiner-image/fullval.log`; then `semantics.log`): the images do not help.**

  | Full val | VPQ | Object PQ 0 / 1 / 2 / 3 s | AP at 0 s | Stuff PQ | mIoU 0 / 3 s | IoU 0 / 3 s | Found / bloated at 0 s |
  |---|---|---|---|---|---|---|---|
  | r1 (25%), new options | 9.5 | 12.8 / 9.9 / 8.2 / 6.5 | 35.7 | 37.7 | 36.2 / 27.4 | 68.6 / 64.4 | 21.9 / 9.1% |
  | r3 (r1 + images) | 9.5 | 12.9 / 9.9 / 8.1 / 6.6 | 35.8 | 37.5 | 36.4 / 27.4 | 69.0 / 64.9 | 22.0 / 9.6% |

  - **The occupied true object voxels at 0 s get their class as often as before:** pedestrians 51% (r1 51%), cones 53% (52%), bicycles 43% (44%), motorcycles 46% (46%), construction vehicles 56% (54%), cars 88% (87%). Coverable objects at 0 s 50.5% (49.5%; cars 69.0%, 67.6%), labelled stuff 18.0% (18.5%).
  - So the 25% refiner, given the frozen trunk's level-0 FPN features at every voxel, learns nothing about object classes that the trunk's class probabilities do not already carry. The new options alone lift r1 from 9.1 to 9.5 on full val (the tuned options of 28 Oct against `fill_same_class` and `trim_stuff`).
  - **r3 does use its images, mostly for occupancy (one-off, `tools/panoptic/analysis/quick_eval_noimg.py`):** with the image channels zeroed at inference (the time channel kept), its 300-sample score falls from VPQ 7.1 to 6.8, mIoU at 0 s 34.0 to 33.3, IoU 66.9 to 65.6, pedestrians 18.7 to 17.2, motorcycles 30.9 to 29.6, cones 20.3 to 19.2. So the image path is not ignored; the frozen level-0 features carry little about object classes beyond the trunk's own outputs. Training the refiner harder on its images (dropping the trunk's channels) would not change that; the backbone would have to learn.
- **`thing_bias` (29 Oct, refiner test option and test; 13 refiner tests):** added to the object classes' logits before the refiner's argmax, so voxels it finds nearly as likely an object as stuff become objects; a test-time trade of stuff precision for object recall against the 18% of objects at 0 s that are covered but labelled stuff. Swept on the best model, first 1000 val samples, 0 / 0.5 / 1 / 2 (`work_dirs/queues/s2_refiner_thingbias_sweep.sh`, `s2-refiner/thingbias_sweep.log`).
  - **Result: it lowers VPQ at every setting (negative result; it stays 0):**

    | thing_bias | VPQ | Object PQ 0 s | Found / bloated at 0 s | Unclaimed at 0 s | FP voxels on / off objects | mIoU 0 s |
    |---|---|---|---|---|---|---|
    | 0 | **7.2** | 10.7 | 13.0 / 9.7% | 5.4% | 9.0 / 25.3 | 37.5 |
    | 0.5 | 7.1 | 10.5 | 12.7 / 11.3% | 6.1% | 8.4 / 26.9 | 37.3 |
    | 1 | 6.8 | 10.2 | 12.4 / 13.1% | 6.7% | 7.7 / 28.6 | 37.0 |
    | 2 | 6.2 | 9.4 | 11.4 / 17.2% | 7.9% | 6.5 / 31.5 | 36.0 |

  - The voxels it turns into objects are mostly next to objects the head already claims (bloat 9.7 to 17.2%) or away from any object (false positives off objects 25.3 to 31.5), not the missed objects themselves. The covered-but-stuff objects are not near ties the refiner can be nudged out of.
- **Where the grouping loss is, class by class (29 Oct, CPU, r1's full-val output with the new options, `preds_newopts`):**
  - **Components cannot replace the head's IDs:** B2 (3D connected components of the refined classes, linked by ego motion and IoU) scores VPQ 6.5 against the head's 9.5 on the same voxels, and loses for every class but motorcycles (4.4 against 4.3). Barriers fall from 9.9 to 0.9, as a row of touching barriers is one component. So no per-class choice between the two gains anything (the best per class gives 9.5).

    | Class | Head IDs | Components | Perfect grouping (oracle, r1 old options) |
    |---|---|---|---|
    | Barrier | 9.9 | 0.9 | 31.1 |
    | Bicycle | 5.6 | 5.3 | 9.2 |
    | Bus | 18.0 | 14.9 | 14.7 |
    | Car | 21.3 | 10.9 | 26.0 |
    | Construction vehicle | 7.6 | 6.8 | 6.8 |
    | Motorcycle | 4.3 | 4.4 | 7.3 |
    | Pedestrian | 1.1 | 0.9 | 5.2 |
    | Cone | 5.6 | 4.6 | 11.3 |
    | Trailer | 8.5 | 5.3 | 18.5 |
    | Truck | 13.1 | 10.5 | 13.8 |

  - **How the head's IDs fail at 0 s (every 20th val sample, camera mask; one-off `tools/panoptic/analysis/barrier_errors.py`).** Each true object counts once: uncovered (under half its voxels occupied), matched (a segment of its class with IoU > 0.5), mostly without ID, split (two segments each hold 20% of it), merged (its best segment holds 20% of another object of the class), other.

    | Class | Objects | Matched | Merged | Split | Occupied, no ID | Uncovered | Other |
    |---|---|---|---|---|---|---|---|
    | Barrier | 1020 | 15.3% | 19.2% | 18.8% | 21.6% | 17.1% | 8.0% |
    | Cone | 632 | 7.1% | 12.5% | 1.9% | **39.1%** | 19.3% | 20.1% |
    | Car | 2478 | 38.9% | 8.4% | 2.8% | 15.7% | 18.1% | 16.1% |
    | Trailer | 117 | 15.4% | 12.0% | 5.1% | 16.2% | 29.1% | 22.2% |

    - Barriers are 2.4 m long at the median (19 voxels) and the head's barrier segments 3.4 m (23 voxels); 38% of them hold two or more barriers. The head cuts rows of barriers in the wrong places as often as it merges them.
    - A large share of objects is covered by the refined voxels but left without an ID, most of all cones. PQ arithmetic: a new segment that is right with probability p and IoU q raises a class's PQ when p q > PQ / 2, so for cones (5.6) about one new segment in twelve right is enough.
  - **Test: the head's IDs plus components on the voxels left without ID** (`tools/panoptic/analysis/head_plus_components.py`, minimum component sizes 1, 4 and 10, linked as in B2): **VPQ 8.1 / 8.3 / 8.5 against 9.5 (negative result).** Every class falls or stays level (cones 5.3 / 5.5 / 5.6 against 5.6, cars 18.4 / 18.7 / 19.0 against 21.3, trucks about 10.6 against 13.1), ID switches rise from 173 to about 725, and only AP gains (0 s 35.7 to 38.9, from the extra low-scored segments). The voxels the head leaves without an ID are mostly false positives, and the objects counted above as occupied but without ID do not come out as segments of their own: their voxels join false-positive voxels nearby.
  - **With true classes, the same components pay off (class oracle; `RELABEL=1`, the forecast's voxels on a true object take its class, nothing else changes):**

    | Class | Head IDs | + true classes | + true classes + components (min 10) |
    |---|---|---|---|
    | Barrier | 9.9 | 10.0 | 13.1 |
    | Bicycle | 5.6 | 5.8 | **25.1** |
    | Bus | 18.0 | 18.5 | 15.0 |
    | Car | 21.3 | 21.8 | 20.5 |
    | Construction vehicle | 7.6 | 8.0 | **17.1** |
    | Motorcycle | 4.3 | 4.6 | **16.8** |
    | Pedestrian | 1.1 | 1.1 | **8.5** |
    | Cone | 5.6 | 5.7 | **10.0** |
    | Trailer | 8.5 | 9.5 | 9.7 |
    | Truck | 13.1 | 15.3 | 15.6 |
    | **VPQ** | **9.5** | **10.0** | **15.2** (ID switches 5891, 3.6% of true tracks) |

    - True classes inside the head's own segments add only 0.5: its segments mostly have the right majority class already.
    - The objects the forecast covers but the head leaves without an ID come out as segments of their own once their voxels carry the right class: a class boundary separates them from the false-positive voxels around them. With the refiner's classes, the same components lower VPQ (above).
    - Components hurt buses and cars, which the head already groups; taking the better of the two per class gives 15.6.
  - **Conclusion:** neither post-process (a class bias, components) recovers the headroom on its own. For barriers, the head's cuts are wrong (a learned grouping problem); for the small classes, the objects are covered but carry the wrong class, and correct classes plus components would recover most of them. Object-voxel classes are the larger lever under the current pipeline, sized next by partial oracles (a share of the objects relabelled; only the voxels predicted as stuff, or only those predicted as another thing class).
  - **Partial class oracles (same setup, components of at least 10 voxels; a fixed share of the objects by a hash of scene and ID):**

    | Object voxels given their true class | VPQ | Better of head / components per class |
    |---|---|---|
    | none (the refiner's classes) | 8.5 | 9.5 |
    | 25% of the objects | 10.6 | 11.3 |
    | 50% of the objects | 12.5 | 13.0 |
    | all | 15.2 | 15.5 |
    | only the voxels predicted as stuff | **13.8** | **14.4** |
    | only the voxels predicted as another thing class | 9.3 | 9.8 |

    - The gain grows about linearly, +1.5 VPQ per quarter of the objects.
    - Almost all of it is objectness: object voxels the refiner calls stuff, mostly manmade (above: 19% of pedestrian voxels, and the majority class of 48% of the stuff-labelled pedestrians and 43% of the barriers). Confusions between thing classes cost about 0.3.
    - Per class with all stuff voxels fixed: bicycles 22.4, motorcycles 14.2, construction vehicles 15.8, pedestrians 8.3, cones 9.4, barriers 12.7.
  - **What would fix objectness:** r3 gave the refiner frozen image features through a 1×1 projection, so it had no spatial context in the image and learned only through the 3D loss, where one pixel serves every voxel on its ray (free in front of a pedestrian, the pedestrian, the wall behind it) and the trunk's class probabilities dominate. A small 2D head with 3×3 convolutions on the current views, supervised directly in the image, would learn what each cell shows; its class probabilities, sampled at the voxel centres as in r3, would feed the refiner. Components on the voxels left without an ID would then be added for the small classes only.
- **r5: the refiner with a 2D head trained on the labels rendered into the views (29 Oct; `configs/panoptic/ablations/r5_refiner_image_head.py`, `work_dirs/r5-refiner-image-head/`):**
  - **Targets (`loaders/pipelines/render_labels.py`, `RenderOccLabels2D`, new):** the current frame's camera-visible labelled voxels are drawn into its 6 views at stride 4 (64 × 176), after the image augmentation (whose `lidar2img` they use). A voxel covers the cells its 8 projected corners span; each cell takes the class of the nearest voxel covering it, and 255 where none does. Rendered voxels rather than projected 3D boxes: they give all 17 classes, including manmade against pedestrian, and agree with the 3D labels. 2 new tests (the nearest voxel on a ray wins; voxels outside the camera mask are left out).
  - **On real training samples (`tools/panoptic/analysis/check_render.py`, 6 samples):** 83-98% of the cells labelled (the crop removes most of the sky), 0.09 s per sample on CPU. Class shares of the labelled cells: road 31%, car 24%, manmade 14%, vegetation 14%, sidewalk 5%, terrain 4%, truck 3.5%, barrier 1.6%, pedestrian 0.75%, cone 0.17%. Overlays on the augmented images line up (cars, walls, vegetation, ground); cells just below a close car can take the car's class, as its voxels' footprints are bounding boxes.
  - **Model (`VoxelRefiner`):** `image_head` (two 3×3 conv layers with GroupNorm on FPN level 0, then 17 class logits and the 16 projected features) and `image_seg_weight` (its class-weighted cross-entropy against the rendered labels, `loss_refine_seg`); `_image_volume` samples the class probabilities with the features (33 channels per height). `SparseWorldPanoptic.forward_train` passes `gt_seg_2d`. 1 new test (the head learns the rendered labels, and its probabilities are sampled); the refiner's 14 tests and the mask head's 3 pass.
  - **Config:** r3 plus `image_head=128`, `image_seg_weight=1.0`, and the render step in the train pipeline; 25% / 6 epochs from S2 + MLN, as r1-r4.
  - **Smoke test (GPU 1, 57 steps):** 0.94 s per step, 5.3 GB, losses finite (`loss_refine_seg` 2.0 after 50 warm-up steps); the checkpoint loads strictly and `infer_sweep.py` runs on it.
  - **Launched 29 Oct 21:12 (`work_dirs/queues/r5_refiner_image_head.sh`):** GPUs 1 and 2 beside the full-val runs of r4 and the best model; 0.84 s per step, 5.4 GB per GPU, 3517 steps per epoch, about 5.5 h; `loss_refine_seg` 2.03 at step 50, 1.57 at step 100. Then full val with `--save-dir`, and on CPU per-class VPQ, b6 (below) and the classes of the occupied object voxels (`semantics.log`, as for r1 and r3).
  - **b6 (`baselines.py`, new, with a test; 12 tests pass):** `tools/panoptic/analysis/head_plus_components.py` as a baseline: a model's saved output with its IDs kept and the object voxels without an ID split into components (`--min-voxels`, `--component-classes`), linked as in B2; `--relabel` with the new `--relabel-from` (all, stuff, thing) and `--relabel-share` gives the class oracles above (both also for ub).
  - **Epochs 1-5, 300 samples: VPQ 5.4 / 5.9 / 7.0 / 6.7 / 6.9** (r3 4.2 / 5.8 / 6.3 / 6.6 / 6.9): ahead early, level by epoch 5; epoch 6 is scored on full val only. Stuff PQ 34.4 at epoch 5 (r4 34.2).
  - **Full val (`fullval.log`, 30 Oct): VPQ 9.5**, object PQ 12.9 / 9.9 / 8.2 / 6.5, AP 35.8 at 0 s, stuff PQ 37.8, mIoU 36.6 / 27.6, IoU 69.3 / 65.2, found / bloated 22.0 / 9.7% at 0 s: level with r1, r3 and r4.
  - **The object voxels' classes barely move (`semantics.log`):** the occupied true object voxels at 0 s are right for pedestrians 52% (r3 51%), cones 54% (53%), bicycles 44% (43%), motorcycles 49% (46%), construction vehicles 57% (56%), cars 88% (88%). The stuff-labelled objects still go mostly to manmade (pedestrians 47%, barriers 47%, cones 36%).
  - **b6 on r5 (components of at least 10 voxels): VPQ 8.5**, as on r1: with these classes the components still hurt.
  - **Negative result:** a 2D head supervised in the image, on the frozen level-0 features, does not give the voxels better object classes. Next, which part fails: the 2D head's own classes, or the lift, where every voxel on a ray samples the same cell (`tools/panoptic/analysis/lift_check.py`).
  - **Which part fails (30 Oct; `tools/panoptic/analysis/lift_check.py`, every 20th val sample, 301 samples, `r5-refiner-image-head/lift_check.log`):** the 2D head's argmax against the rendered labels; then, on the occupied camera-visible true voxels at 0 s, the refiner's class against the 2D class lifted only onto the voxel each image cell shows (a z-buffer of the true voxels, as a perfect depth would give, or of the refined prediction's voxels, as inference could do); then per object, the majority class with the lifted class wherever the z-buffer shows the voxel and the refiner's elsewhere.

    | True class | 2D recall (cells) | Voxels shown, true / predicted z-buffer | Refiner / 2D right on the shown voxels, true z-buffer | Objects right: refiner / lifted, predicted z-buffer / lifted, true z-buffer |
    |---|---|---|---|---|
    | Pedestrian | 64.0% | 39.4 / 7.3% | 27.3 / **59.6%** | 39.2 / 40.9 / **51.6%** |
    | Cone | 50.6% | 58.7 / 23.6% | 48.8 / 56.4% | 49.4 / 48.7 / 53.5% |
    | Bicycle | 25.7% | 36.1 / 9.7% | 23.3 / 16.1% | 33.3 / 29.2 / 34.4% |
    | Motorcycle | 23.3% | 32.9 / 8.5% | 39.9 / 32.3% | 46.2 / 41.8 / 42.9% |
    | Barrier | 79.4% | 42.8 / 20.9% | 72.1 / 73.2% | 73.0 / 72.5 / 74.4% |
    | Car | 82.5% | 33.0 / 13.6% | 70.2 / 83.9% | 80.6 / 80.4 / 82.8% |
    | All objects | | | | 64.5 / 64.4 / 68.5% |

    - **The 2D head is mediocre on the small classes** (pedestrians 64%, cones 51%, bicycles and motorcycles about 25% of their cells; manmade takes 17-35% of each) on the frozen level-0 features.
    - **With the prediction's own visibility the lift adds nothing** (64.4% of the objects right against 64.5%): the refined voxels in front hide most true object voxels (pedestrians: 7.3% of their voxels shown, against 39.4% in the labels), and where the prediction does show a pedestrian voxel, the refiner is already right 72%.
    - **With perfect visibility it would add 4 points of objects** (68.5%; pedestrians 39 to 52%), worth about +0.7 VPQ by the partial-oracle slope (+1.5 VPQ per quarter of the objects relabelled).
    - **Conclusion:** the small objects fail on geometry first: the forecast does not put voxels where they are, so neither better image classes (r5) nor a visibility-aware lift can label them. A trainable image branch with a depth head is capped by the same visibility, so the refiner line ends here: 9.5 at 25% for r1-r5, 10.2 on all the data.
  - **What the trunk's own weighting does (30 Oct; `forecast_misses.py` per class, released trunk `e0/preds`, first 2000 val samples, 0 s).** Its Chamfer already weights the true points of bicycles, cones and construction vehicles 10× (`rare_classes` [0, 2, 5, 8], `rare_weights` 10; true points without a prediction within 0.2 m 5×), not pedestrians, motorcycles or barriers:

    | Class | Objects | Coverable | Near | Absent | Stuff | Class |
    |---|---|---|---|---|---|---|
    | Pedestrian | 14402 | 14.1% | 38.6% | **31.9%** | 15.0% | 0.3% |
    | Motorcycle | 586 | 17.9% | 41.3% | **27.6%** | 13.0% | 0.2% |
    | Bicycle (10×) | 1131 | 20.4% | 38.7% | **15.1%** | 25.4% | 0.4% |
    | Cone (10×) | 7989 | 18.4% | 44.4% | **11.5%** | 20.2% | 5.5% |
    | Construction vehicle (10×) | 571 | 30.8% | 20.8% | 31.3% | 12.4% | 4.6% |
    | Barrier | 11211 | 45.1% | 29.1% | 17.5% | 7.9% | 0.4% |
    | Car | 16723 | 53.8% | 17.3% | 22.9% | 4.3% | 1.6% |

    - The weighted small classes are absent half as often as pedestrians and motorcycles (11-15% against 28-32%), but no more often coverable: they end as near misses or stuff instead. Confounded (cones stand still by the road, pedestrians move), but consistent with the weighting pulling points toward them.
- **g1: the trunk's Chamfer weights pedestrians, motorcycles and barriers too (30 Oct, decided over consolidating at 10.2 and a trainable image branch; `configs/panoptic/ablations/g1_trunk_rare_weights.py`, `work_dirs/g1-trunk-rare/`).**
  - **Design:** S2 + MLN with the trunk training on its own losses only, `rare_classes` [0, 1, 2, 5, 6, 7, 8] (adds barrier, motorcycle, pedestrian at 10×). The instance head and the image backbone are frozen, so no instance gradient reaches the trunk (the S3 collapse came from it). The forecaster and neck train at 2e-5, as recipe test R1, which drifted the forecast only slightly over 3,126 steps. The trunk's own clipping (35) and weight decay (0.01) replace the decoder's (0.1 and 0.05), which would hold the trunk's updates back. 25% / 6 epochs from `s2-mln/epoch_12.pth`.
  - **Checks:** `rare_classes` reaches the trunk's `train_cfg`. Only `pts_bbox_head` (52.6M) and `img_neck` (3.3M) train; the backbone and instance head stay in eval mode. Smoke test (GPU 1, 57 steps): 1.15 s per step, 6.9 GB, losses finite.
  - **Scoring (new options):** `infer_sweep.py --save-trunk` writes the trunk's own forecast (its decoding before the head's merge). On S2 + MLN it reproduces E0's `val.py` predictions to within 8-24 of about 60k voxels per frame, from GPU non-determinism, with no class differences. `forecast_misses.py --per-class` adds a row per object class.
  - **Queue (`work_dirs/queues/g1_trunk_rare.sh`, started 30 Oct 06:39):** GPUs 1 and 2 (1.0 s per step, 7.2 GB, about 6.5 h), epoch scores on GPU 1 with the watchdog at trunk mIoU 25.5 at 0 s (released 27.0 on its 300 samples). Then full val with `--save-trunk` (VPQ with the frozen head on the new trunk, the trunk's mIoU) and the per-class split against E0's (`e0/misses_per_class.log`).
  - **E0 per class on full val (`e0/misses_per_class.log`, 0 s; its objects row reproduces 38.0 / 27.1 / 22.8 / 10.1 / 1.9):** absent / coverable for pedestrians 31.1 / 13.5%, motorcycles 26.9 / 18.4%, barriers 14.3 / 46.5%, bicycles 16.5 / 16.6%, cones 13.3 / 14.4%, cars 23.3 / 53.4%.
  - **Go / no-go:** go if pedestrians and motorcycles are absent clearly less often at 0 s (5 points or more) and coverable more often, with the trunk's mIoU over 1-3 s within 0.5 of E0's 25.40 and IoU within 1 point of 48.69. Then the refiner and the head are retrained on the new trunk. Otherwise the forecast's geometry stays as released, and the thesis consolidates at 10.2.
  - **Training (done 30 Oct 12:40):** trunk mIoU at 0 s on the 300 samples 27.1 / 27.0 / 27.1 / 27.3 / 27.2 over epochs 1-5 (released 27.0), so the watchdog never came close; VPQ with the frozen head 3.5-3.9 (S2 + MLN 3.6-3.7).
  - **Full val (`g1-trunk-rare/fullval.log`, epoch 6, the frozen S2 + MLN head):** **VPQ 6.6** (S2 + MLN 6.49), object PQ 8.9 / 6.8 / 5.6 / 4.5 (8.8 / 6.7 / 5.5 / 4.5), AP 32.0 at 0 s (31.5), found 17.1% at 0 s (17.1%), stuff PQ 26.1 (26.1). The trunk is intact: mIoU 31.5 / 28.0 / 25.5 / 23.2 (E0 31.25 / 27.81 / 25.31 / 23.09; 25.57 over 1-3 s against 25.40), IoU 51.4 / 50.2 / 48.8 / 47.0 (48.67 over 1-3 s against 48.69).
  - **Per-class split at 0 s (`g1-trunk-rare/misses.log`; E0 in brackets):**

    | Class | Coverable | Near | Absent | Stuff |
    |---|---|---|---|---|
    | Objects | 39.4% (38.0) | 26.4% (27.1) | 22.1% (22.8) | 10.2% (10.1) |
    | Pedestrian (new 10×) | 16.9% (13.5) | 37.2% (38.3) | 28.4% (31.1) | 16.3% (15.9) |
    | Motorcycle (new 10×) | 21.1% (18.4) | 38.3% (41.0) | 25.9% (26.9) | 11.9% (11.2) |
    | Barrier (new 10×) | 49.9% (46.5) | 24.9% (27.0) | 13.2% (14.3) | 11.6% (11.9) |
    | Bicycle (10× before) | 17.1% (16.6) | 39.2% (41.2) | 16.6% (16.5) | 26.6% (25.4) |
    | Cone (10× before) | 14.9% (14.4) | 43.8% (45.2) | 13.0% (13.3) | 23.1% (22.4) |
    | Car | 53.5% (53.4) | 18.2% (17.9) | 23.2% (23.3) | 3.9% (4.1) |

    The shift holds over the horizon: pedestrians absent 2.7 / 2.7 / 2.9 / 3.2 points less often at 0-3 s, barriers coverable 3.4 / 3.0 / 2.8 / 3.4 points more often, all objects coverable +1.4 / +0.9 / +0.8 / +0.8.
  - **Verdict: no-go by the rule set beforehand.** Absent fell 2.7 points for pedestrians and 1.0 for motorcycles, not 5. The gain is real but small: the three new classes are coverable about 3 points more often (pedestrians mostly from absent objects, motorcycles and barriers mostly from near misses), with no cost to the trunk. The frozen head does not use it (found 17.1% unchanged, VPQ +0.1). It is also not attributed: there is no control (the same fine-tune without the new classes), so part of it may come from the fine-tune alone.
  - **Swap check (30 Oct 15:52-17:55, `work_dirs/queues/g1_swap.sh`; `g1-trunk-rare/swap_fullval.log`, `swap_misses.log`, `baselines/g1_swap_real`):** the best model's refiner, unchanged, on g1's trunk and neck (`g1-trunk-rare/swap_refiner.pth`: g1 and the best model differ from S2 + MLN in exactly those modules and the refiner). The question was whether the refiner turns the extra coverable objects into VPQ (about +0.3 if it kept its share of the ceiling).
    - **VPQ 10.23 against 10.15** (+0.08, the size of run-to-run noise): object PQ 13.6 / 10.6 / 8.9 / 7.2 (13.6 / 10.6 / 8.7 / 7.1), AP 36.5 at 0 s (36.3), found 22.5% at 0 s (22.5%), stuff PQ 38.3 (38.3), mIoU 36.8 / 27.6 (36.6 / 27.6), IoU 68.9 / 64.4 (68.9 / 64.3).
    - **Per-class VPQ (best model → swap):** pedestrians 1.2 → 1.5, bicycles 6.1 → 7.1, motorcycles 5.5 → 5.7, barriers 10.2 → 10.4, trailers 9.4 → 10.0; cars 22.0 → 21.9, trucks 14.1 → 13.8, buses 18.7 → 18.3, construction vehicles 8.5 → 8.3, cones 5.7 → 5.5.
    - **The geometry gain survives the refiner** (per class at 0 s; the best model's own split, new: `s2-refiner/misses_per_class.log`):

      | Class at 0 s | Coverable: best model → swap | Absent | Covered, labelled stuff |
      |---|---|---|---|
      | Objects | 51.4 → 52.1% | 9.5 → 9.0% | 18.7 → 18.6% |
      | Pedestrian | 22.1 → 25.7% | 23.2 → 20.9% | 23.8 → 24.1% |
      | Motorcycle | 26.9 → 29.6% | 16.1 → 15.0% | 25.9 → 25.4% |
      | Bicycle | 28.1 → 30.1% | 7.3 → 7.3% | 41.2 → 40.1% |
      | Barrier | 60.2 → 61.7% | 2.3 → 1.9% | 21.9 → 21.4% |
      | Cone | 34.0 → 33.5% | 4.0 → 4.1% | 33.0 → 33.1% |
      | Car | 69.2 → 68.8% | 6.2 → 6.2% | 11.1 → 11.1% |

    - **Verdict: no-go confirmed; the thesis consolidates at 10.2, as decided beforehand.** A quarter of pedestrians are now coverable at 0 s, yet their VPQ is 1.5. They are lost in the head: a quarter are labelled stuff, and their coverable share falls to 6.5% at 3 s. The forecast's geometry is not what loses them. Retraining the refiner on g1's trunk would have to add much more than the swap's +0.08 to matter, so neither it nor a control run is worth its cost. g1 is a negative result for the thesis: weighting the trunk's Chamfer toward small classes makes about 3 points more of them coverable, at no cost to the trunk, but does not move VPQ. After the refiner, labelling covered objects as stuff (18.7% of objects at 0 s; bicycles 41%, cones 33%) loses more objects than missing geometry (9.5%), except for pedestrians.
- **A second stage on the best model's own segments (30 Oct; one more research attempt instead of consolidating; `work_dirs/seg-oracles/`; `tools/panoptic/analysis/`: `seg_oracles.py`, `seg_features.py`, `seg_cv.py`, `seg_drop_eval.py`, `shell_check.py`, `seg_trim_eval.py`, `vox_trim.py`):** what rejecting, reclassifying or trimming the predicted object segments after the post-process could add, with the evaluator's own matching (same class, IoU > 0.5) deciding true and false positives per frame.
  - **Oracles (full val, `s2-refiner/preds`):**

    | Oracle on the best model's output | VPQ |
    |---|---|
    | Real | 10.15 |
    | Every false-positive segment loses its ID (perfect rejection) | 14.25 |
    | Only the false positives touching no true object (IoU < 0.1) | 11.30 |
    | Segments over a true object of another class take its class | 10.80 |
    | Rejection and classes | 15.03 |
    | b6's proposals (components of at least 10 voxels added): as is / rejection and classes | 9.00 / 15.76 |
    | **Each segment keeps only the voxels of its best true object (IoU ≥ 0.1): perfect trimming** | **23.95** |
    | Perfect trimming, then perfect rejection | 29.83 |

    By what the trimmed voxels truly are (first 600 val samples; real 7.05, all 18.29): only the free ones 11.86, only stuff 9.17, only another object's 8.38. The precision of the segments' voxels is the largest loss left on the real head's segments, and most of it is predicted occupancy in free space.
  - **Where the extra voxels lie (every 10th val sample, `shell_check.log`):** segments at IoU 0.3-0.5 with a true object are almost as many as the true positives (6,632 against 7,951 segment-frames). Their extra voxels are 63% free, 20% stuff and 17% another object; 37% on the object's side toward the ego, 32% across, 23% away, 9% above or below; 28% one voxel from the object, 49% three or more. Without them, 75% of these segments would pass IoU 0.5.
  - **Learned rejection (`seg_cv.py`; 25 segment features: shape, position, class purity, the head's score, neighbours, the same ID in the other frames; gradient boosting, 2-fold scene split of val):** AUC 0.80, against 0.67 for the head's score. One threshold for all classes costs more than it gains (p < 0.02: 10.30; 0.1: 9.84), as VPQ averages the classes and the rare classes' few true positives are expensive. Dropping only where p·IoU < ½·VPQ of the class (the break-even of PQ) gives 10.19, and the best threshold per class, chosen on val's own labels, 10.61.
  - **Heuristic trimming (`seg_trim_eval.py`):** only the voxels within the class's p95 radius (train labels) of the segment's densest column keep the ID: 10.29 (0.85 times the radius: 10.30; 0.7 and 0.5 times hurt on 600 samples); the largest connected component alone: +0.06 on 600 samples.
  - **Learned voxel trimming (`vox_trim.py`; 18 per-voxel features: position in its segment along the ego ray, across it, in height and from its core, neighbours, the segment's class, size and score; gradient boosting on 3.9M voxels of every 6th val sample, 2-fold scene split):** held-out AUC 0.69 (cars 0.72, pedestrians 0.69). Trimming removes true object voxels too fast: below p 0.3 it removes 36% of the extra voxels and 15% of the object's, and VPQ falls to 9.02 (0.4: 7.45; 0.5: 5.34).
  - **Negative result:** the headroom is large (perfect trimming 23.95, perfect rejection 14.25), but the prediction alone does not say which segments or voxels are wrong. That is the same finding as the refiner's `id_occ_thr` sweep. Telling a segment's true voxels from its extras needs image evidence for where the surface is: the refiner's own task, which r2-r5 did not improve. The second stage is not pursued.
  - **Train-split predictions (started 30 Oct 19:00, `work_dirs/queues/s2r_train_preds.sh`):** the best model on an eighth of the train scenes (175 scenes, 7,034 samples; `seg-oracles/train_q{a,b}.pkl`, configs `seg-oracles/s2r_infer_train_{a,b}.py`), GPUs 1 and 2, for tuning a second stage away from val; with the negative result above, their use is the train-split scores (how far the best model fits its training data).
- **The whole pipeline fits its training scenes far better than val (30-31 Oct; `seg-oracles/train_infer_{a,b}.log`, `train_miou_300.log`):**

  | Best model (`s2-refiner/epoch_6.pth`), the same inference | Train scenes | Val |
  |---|---|---|
  | VPQ, an eighth of the train scenes (7,034 samples, two halves) / full val | **37.0 / 35.6** | **10.2** |
  | Object PQ at 0 s / stuff PQ, the same | 39.5 / 77.0 | 13.6 / 38.3 |
  | First 300 samples: VPQ | 29.7 | 7.6 |
  | First 300 samples: the trunk's own mIoU at 0 / 1 / 2 / 3 s | **52.8** / 51.4 / 49.5 / 46.8 | **27.0** / 23.8 / 21.6 / 19.8 |
  | First 300 samples: refined mIoU / IoU at 0 s | 64.4 / 87.8 | 34.3 / 67.3 |

  - **The released trunk (70 epochs on all the train scenes) nearly doubles its mIoU on them.** So every module trained on its frozen outputs (the instance heads, the refiner) learned from forecasts much cleaner than those it gets at test time. The refiner meets about 53 mIoU in training and 27-31 at test, and it learned to correct the smaller errors of the former. This is a plausible reason why so many head and refiner variants land at the same scores on val.
  - **What it suggests (not run):** train the downstream modules on val-like forecasts, from trunk outputs degraded toward the val error (stronger image augmentation or fewer history frames for the frozen trunk, or noise on its points and classes), calibrated so the trunk's train mIoU drops to about 30.
- **r6: the refiner with a depth head (31 Oct, the user's choice after the second stage; `configs/panoptic/ablations/r6_refiner_depth.py`, `work_dirs/r6-refiner-depth/`):**
  - **Idea:** r3-r5 sampled each view at every voxel of a ray alike, so the image could not say where along the ray the surface is. That is what the second stage lacked to trim the segments' extra voxels, which are mostly free and lie mostly toward the ego.
  - **Targets (`RenderOccLabels2D(with_depth=True)`, new):** beside `gt_seg_2d`, `gt_depth_2d`: the centre depth (along the camera axis) of the nearest camera-visible labelled voxel per cell at stride 4, 0 where none. These are labels, not LiDAR input. On real training samples, 97-99% of the cells see a labelled surface, at a median of 5-6 m (95th percentile 16-24 m).
  - **Model (`VoxelRefiner`):**
    - `depth_bins` gives `image_depth`, a 1×1 convolution on the 2D head's features (`image_net`): 112 bins of 0.5 m over 1-57 m, plus one bin for no surface in range. `image_depth_weight` adds its cross-entropy against the rendered depths' bins (`loss_refine_depth`).
    - `_depth_evidence`: from the views that see a voxel, the probability that the first surface on its ray lies at its depth (a 3D `grid_sample` of the bins' probabilities at u, v and depth), beyond it (one minus the running sum: the voxel is visible free space) and in front of it (hidden).
    - The 2D class probabilities are weighted by the first, so a view's class sits on the voxel it shows.
    - Adds 3 + 17 channels per height to r5's.
  - **Tests (75 pass):** 4 new (`test_render_labels.py`: the depth per cell; `test_voxel_refiner.py`: the depth targets' bins, the surface / free / hidden evidence and the weighted classes on the one-camera scene, and the depth head learning the rendered depths).
  - **Smoke test (GPU 2):** 0.74 s per step, 6.9 GB; the depth loss starts at 4.87 (uniform: ln 113 = 4.73); the checkpoint's test step runs.
  - **Queue (`work_dirs/queues/r6_refiner_depth.sh`, started 31 Oct 00:59):** GPUs 1 and 2, 25% / 6 epochs from S2 + MLN as r1-r5 (0.99 s per step, 7.1 GB; the depth loss 4.04 by step 100), epoch scores on GPU 1. Then full val with `--save-dir`, per-class VPQ, the per-class forecast-miss split and `semantics.log`, against r5 (VPQ 9.5 at 25%).
  - **Epoch scores (300 samples; r5's at the same epoch in brackets, r5's epoch 6 went to full val only):**

    | Epoch | VPQ | Object PQ, 0 s | Stuff PQ, 0 s | mIoU / IoU, 0 s |
    |---|---|---|---|---|
    | 1 | 5.4 (5.4) | 7.6 (7.7) | 31.9 (32.8) | 32.0 / 65.6 (32.1 / 65.8) |
    | 2 | 5.4 (5.9) | 7.9 (8.7) | 33.0 (32.8) | 32.1 / 65.5 (32.5 / 65.7) |
    | 3 | 6.1 (7.0) | 8.9 (9.8) | 33.1 (33.5) | 32.8 / 66.3 (33.4 / 66.4) |
    | 4 | 6.7 (6.7) | 9.7 (9.6) | 33.9 (34.0) | 33.6 / 65.6 (33.5 / 65.7) |
    | 5 | 7.1 (6.9) | 10.0 (9.6) | 34.6 (34.4) | 33.9 / 67.1 (33.9 / 67.1) |
    | 6 | 7.2 | 10.2 | 34.7 | 33.9 / 67.0 |

    - **Trunk mIoU:** 27.0 throughout (guard 24.0).
    - **Depth loss:** 2.60 / 2.57 / 2.49 / 2.55 / 2.54 / 2.53 at the ends of epochs 1-6 (single steps, so noisy): flat after epoch 3.
    - **Against the other 25% refiners:**
      - **At epoch 3:** r1 4.9, r2 6.1, r3 6.3, r4 5.9, r5 7.0. r6 trailed r5 by 0.9.
      - **At epoch 6:** r1 5.6, r2 6.8, r3 7.1, r4 6.7 (r5 6.9 at epoch 5). r6 caught up and ended highest, by a margin within these scores' noise.
      - **These quick scores have not ranked full val well:** r1's 5.6 still ended near r5's 9.5 on full val.
  - **The depth head (`tools/panoptic/analysis/depth_check.py`, `depth_check_epoch1.log` and `depth_check_epoch6.log`; every 20th val sample, and for epoch 1 also every 12th of the train scenes in `seg-oracles/train_qa.pkl`):** against the rendered depths, over the cells with a surface in range:

    | Epoch, cells | Abs rel | δ < 1.25 | Best bin within 0.5 / 1 m | Median error |
    |---|---|---|---|---|
    | 1, val, all | 0.311 | 59.4% | 30.2 / 46.1% | +0.10 m |
    | 1, val, objects | 0.490 | 48.7% | 30.3 / 51.6% | +0.69 m |
    | 1, train, all | 0.310 | 60.6% | 31.0 / 47.4% | +0.15 m |
    | 1, train, objects | 0.503 | 47.1% | 30.6 / 51.9% | +0.77 m |
    | 6, val, all | 0.277 | 64.6% | 34.4 / 51.1% | +0.11 m |
    | 6, val, objects | 0.416 | 57.5% | 35.3 / 57.8% | +0.44 m |

    - **It generalises:** train and val score alike, unlike the trunk (52.8 against 27.0 mIoU).
    - **It improves with training, but stays coarse:** by epoch 6 the most likely bin is within 1 m of an object's surface for 58% of the cells. The expected depth puts objects 0.4 m too far (0.7 m after epoch 1), while their most likely bin does as well as elsewhere. That fits two-peaked depths at objects' edges: the object, and what lies behind it.
    - **What that means for r6:** an extra voxel just in front of an object's surface is 0.4 m nearer, so one cell's evidence can tell them apart only weakly. The refiner pools it over all the cells and views that see each voxel.
  - **Depth oracle (`work_dirs/queues/r6_depth_oracle.sh`, GPU 2 after training; `tools/panoptic/analysis/depth_oracle.py`, new; `depth_oracle.log`):**
    - **What it runs:** the trained refiner fed the depths of the rendered labels (its depth head's targets) in place of its own, beside the real model on the first 600 consecutive val samples. Each sample runs once per mode, paired. The model is deterministic: two real runs agree on every voxel, class and ID.
    - **Its effect on epoch 2 (3 samples):** it changes 8-14k of about 240k occupied voxels per frame, and the class of 5-10k more.
    - **Result on epoch 6:**

      | Depths | VPQ | Object PQ, by horizon | Stuff PQ, 0 s | mIoU / IoU, 0 s |
      |---|---|---|---|---|
      | Its own | 6.8 | 10.4 / 7.0 / 5.1 / 3.9 | 36.3 | 35.3 / 68.6 |
      | Exact (rendered labels) | 7.0 | 10.7 / 7.2 / 5.3 / 4.0 | 36.0 | 35.6 / 68.6 |

    - **Reading:** exact depths add 0.2 VPQ and leave the occupancy IoU unchanged. So the trained refiner hardly uses depth precision; it presumably learned to lean little on its coarse depths.
    - **What it does not say:** what a refiner trained with exact depths would make of them. That would take a training run with the rendered depths as its input: an oracle, not a model (labels as input).
  - **What decides it:** VPQ against r5's 9.5 at the same 25% recipe, and how many objects the refined voxels cover at 0 s (`misses.log`, against the 25% refiner's). If it gains, all the data as for the best model (from 9.5 at 25% to 10.2).
  - **Full val (31 Oct 07:48; `fullval.log`, `analyse.log`, `baselines/r6_real`, `misses.log`, `semantics.log`):**

    | 25% refiner | VPQ | Object PQ, by horizon | AP, 0 s | Stuff PQ | Found / bloated, 0 s | mIoU / IoU, 0 s |
    |---|---|---|---|---|---|---|
    | r1 (no images, new options) | 9.49 | 12.8 / 9.9 / 8.2 / 6.5 | 35.7 | 37.7 | 21.9 / 9.1% | 36.2 / 68.6 |
    | r5 (image head) | 9.53 | 12.9 / 9.9 / 8.2 / 6.5 | 35.8 | 37.8 | 22.0 / 9.7% | 36.6 / 69.3 |
    | r6 (image head + depth) | 9.64 | 13.1 / 10.2 / 8.2 / 6.4 | 36.1 | 37.8 | 22.1 / 9.5% | 36.7 / 69.2 |

    - **Per class (VPQ, r6 against r5):** within 0.2 for seven classes. The rare ones move both ways: trailers 9.1 against 8.2, bicycles 6.3 against 5.7, construction vehicles 7.1 against 7.5. Pedestrians stay at 1.1.
    - **Coverable at 0 s:** 50.6% of the objects (r1 49.3%, the all-data best model 51.4%). Pedestrians 21.7% (20.0%, 22.1%), cars 68.3% (67.6%, 69.2%).
    - **Semantics:** r5's confusions to the point. For example, 49% of the stuff-labelled pedestrians are called manmade (r5 47%), and 53% of the occupied pedestrian voxels are called pedestrian (r5 52%).
  - **Verdict: negative.** r6 gains 0.1 over r5 and 0.15 over r1, which is noise, so it does not go to all the data.
    - **Depth as the refiner reads it does not trim the segments' extra voxels:** found and bloated objects are unchanged.
    - **Depth precision is not the limit for this refiner:** exact depths add 0.2 (the oracle above).
    - **What stays untested:** whether a refiner trained with exact depths would use them. That takes an oracle training run, and its answer bounds what a better depth head could give.
    - **With r3-r5,** images in the refiner, through features, a 2D class head or depth, do not move full-val VPQ at 25%.
- **The best model's own analysis (30 Oct; all-data refiner, `work_dirs/queues/s2_refiner_save_analyse.sh`; `s2-refiner/fullval_saved.log`, `analyse.log`, `misses.log`, `preds/`, `baselines/s2r_real`, `ub_s2r*`, `b3_oracle_s2r`):** the saved full val reproduces **VPQ 10.2** (object PQ 13.6 / 10.6 / 8.7 / 7.1, AP 36.3 at 0 s, stuff PQ 38.3, mIoU 36.6 / 27.6, IoU 68.9 / 64.3, found / bloated 22.5 / 9.6% at 0 s). Its forecast-miss split, perfect-head ceiling (32.5) and B3 (21.3) are in the refiner-vs-trunk table above and its oracle ladder in the ladder table: all slightly above the 25% refiner's, with the same shape. Perfect grouping alone reaches 16.0; perfect object classes on top reach 34.5. Pedestrians are coverable at 0 s for 22.1% (cars 69.2%), and 23.8% of them are labelled stuff.
- **val.py leaves its dataloader workers behind when it is killed for RAM (29 Oct):** r2's `eval_run.sh` ended with exit 137 and saved nothing (val.py writes its predictions only at the end), and 16 workers of the killed val.py runs of r1, v1, s2-refiner and r2 were still alive (parent PID 1, 5 to 11 GB RSS each, the oldest from 28 Oct morning). They need killing by hand; full-val scores come from `infer_sweep.py`, which writes per sample, and r3's watchdog's val.py was stopped.
- **How the ceilings were measured (queued 28 Oct, `work_dirs/queues/r1_save_ceiling.sh`):** after the `trim_stuff` sweep, the tuned refiner's full-val output is saved once (`infer_sweep.py --save-dir`, new: val.py's `--save-preds` format, about 240 KB per sample), then measured on CPU against the trunk's numbers: the forecast-miss split (`forecast_misses.py`; trunk 38.0% coverable at 0 s), the perfect-head ceiling (`baselines.py ub`; trunk 24.7) and true boxes at constant velocity (`baselines.py b3`; trunk 13.3). The ceiling bounds what the voxel-mask head below can reach on these voxels.
- **Idea 2, step 2: masks on the refined voxels (28 Oct; `models/panoptic/voxel_mask_head.py`, `VoxelMaskHead`):**
  - **Design:** the tube head unchanged (queries, decoder, losses; it starts from S2 + MLN's weights), but its mask points are the refined occupied voxels. They are embedded from the refiner's BEV feature of their column, their position and the refined class and occupancy probabilities (a new `voxel_embed`). At inference the refined voxels replace the trunk's before the head runs, so each voxel's own mask decides its ID. In training, only camera-visible voxels are used, because the refiner calls about two thirds of the grid occupied, mostly where nothing is scored.
  - **Code changes:** `TubeQueryHead` gained two hooks for its point source (`_frame_points`, `_predict_points`; the defaults are the old behaviour, and all 57 tests pass). `VoxelRefiner` gained `features`, `refined` and `refine_occupancy`. `SparseWorldPanoptic` gained `freeze_refiner`, and refines first for a head with `needs_refined`. `infer_sweep.py` handles both kinds of head.
  - **Tests:** 3 new; a toy overfit gives one ID per object over time and none on road.
  - **Config:** `configs/panoptic/ablations/v1_voxel_masks.py`, 25% / 6 epochs.
  - **Smoke test:** 28 finite losses, 5.3 GB.
  - **Run:** starts when A9 on all the data pauses after its epoch 6 (decided 28 Oct; resumable from `s2-objpoints/epoch_6.pth`, `WATCH_FROM=7`). With three jobs sharing the GPUs, A9 runs at 2.4 s per step, so its epoch 6 ends about 16:20 on 28 Oct.
  - **Started 28 Oct 16:45 (`work_dirs/v1-voxel-masks/`):** A9 paused at 16:31 after its epoch 6 (300 samples: VPQ 2.6, object PQ 3.9 at 0 s). v1 runs at 1.3 s per step, 3.9 GB per GPU, 2345 steps per epoch, about 5.5 h for 6 epochs; the first losses are finite.
  - **Epoch 1:** the losses fall below the main model's at the end of its training (dice 1.64 against 1.71, mask 0.081 against 0.064, class 0.53 against 0.35; the masks cover different points, so this only shows normal learning). The watchdog's 300-sample score failed for GPU memory: GPU 0 held another user's 5.4 GB job, both trainings, and the all-data refiner's evaluation at the same time, while v1 embeds every occupied voxel at inference (about 310k per frame, the whole grid). The voxel embeddings are now computed in chunks of 65536 (no change in the output; the 3 head tests pass), and the epoch-1 score is rerun by hand (`watch_epoch_1_retry.log`, with the peak memory).
  - **Epoch 1, 300 samples:** VPQ 6.3, object PQ 8.8 / 6.5 / 5.2 / 4.4, stuff PQ 34.4, mIoU 33.3 at 0 s, against the same refiner as a post-process with the tuned options (VPQ 6.7, object PQ 9.5 / 6.9 / 5.6 / 4.5) and the main model (3.7). The head works at inference and is close to the post-process after one epoch of six.
  - **Epoch 2, 300 samples:** VPQ 6.3, object PQ 8.8 / 6.5 / 5.2 / 4.4, the same as epoch 1 to the decimal; mIoU 33.5 at 0 s. A check found no bug: the head's weights move between the epochs (decoder layers, mask and voxel embeddings; trunk and refiner frozen), and on 20 other samples the two checkpoints' IDs differ and score 0.5 and 1.1 VPQ.
  - **Epoch 3, 300 samples:** VPQ 6.6, object PQ 9.2 / 6.9 / 5.3 / 4.6, stuff PQ 34.4. It now matches the post-process with the options it was compared with so far (6.7); with the new options the post-process is higher (see the refiner sweeps).
  - **Epochs 4 and 5, 300 samples:** VPQ 6.6 both (object PQ 9.3 / 7.0 / 5.4 / 4.6 and 9.3 / 6.9 / 5.3 / 4.7): a plateau from epoch 3. Its baseline, the same (25%) refiner as a post-process with the new options on these samples, is being scored (`r1-voxel-refiner/watch_epoch_6_newopts.log`; the first try was killed without output, probably by the host's OOM killer: 37 of 187 GB RAM free beside the two trainings and the save pass).
  - **Baseline on the 300 samples:** the same refiner as a post-process with the new options scores VPQ 6.9 (object PQ 9.8 / 7.1 / 5.8 / 4.5), above v1's 6.6.
  - **Full val, epoch 6 (29 Oct, `v1-voxel-masks/fullval.log`): VPQ 9.2**, object PQ 12.3 / 9.7 / 7.8 / 6.4, AP 38.8 / 31.2 / 25.1 / 20.6, 315 ID switches. At 0 s: found 23.1%, bloated 9.6%, partial 5.6%, unclaimed 3.0%, split 3.5%; false positives on / off 17.3 / 41.3 per 100 objects.
  - **Verdict:** no better than the same refiner as a post-process (9.1 with the earlier options; about 0.3–0.5 more with the new ones, from the sweeps). Per-voxel masks give better-ranked masks (AP +3 at every horizon) and fewer unclaimed objects, but more false positives and the same bloat. The queries still read only the trunk's anchors, whose points mostly mix objects, so the queries cannot separate neighbouring objects better than before; the masks alone do not fix that.
  - **Inference memory:** 6.83 GB reserved at the peak with the chunked embeddings, too close to GPU 0's 7.3 GB free. The masks' Gaussian term is now also computed in chunks of 65536 voxels (`VoxelMaskHead._mask_logits`; same logits), giving 5.35 GB reserved (20 samples).
  - **Full test suite (28 Oct):** 69 pass, plus one CUDA-only test skipped on CPU (`tests/` and `tools/panoptic/test_baselines.py`).
- **A9 two-stage, 25% / 6 epochs, full val:** VPQ 1.43, object PQ 2.0 / 1.4 / 1.2 / 1.0, AP 20.7 / 15.7 / 12.3 / 9.2, stuff PQ 26.1 (the trunk's), mIoU 23.8, IoU 47.0 (`val.py`). On all the data (`work_dirs/s2-objpoints/`), the 300-sample object PQ at 0 s is 2.3 after epochs 1 and 2, then 2.6 / 2.7 / 3.7 after epochs 3 / 4 / 5 (VPQ 2.0 / 2.1 / 2.5). On the same 300 samples the main model (S2 + MLN, epoch 12) scores VPQ 3.7 and object PQ 5.4 at 0 s.
- **The from-scratch prototype run has plateaued:** on the 300 samples, epochs 19 / 20 / 21 score VPQ 3.2 / 3.2 / 3.4 (epoch 16: 3.7), with trunk mIoU 21.5–21.7. It was resumed from epoch 18 after the machine rebooted on 25 Oct at 09:36, which lost epoch 19's progress.
- **Next idea, not started (24 Oct): a box head.** The labels' IDs are box membership (`gen_panoptic_occ3d.py`), and B3 (true 0 s boxes at constant velocity, the label rule on E0's forecast) reaches VPQ 13.3, twice the main model. A tube-query head that regresses per-frame boxes (centre, size, yaw) against the nuScenes boxes and assigns forecast thing voxels by the label rule would bound each segment by its box (bloat, merge, split). Cheap first check: B3 with noisy boxes (centre / yaw / size noise, dropped objects) in `tools/panoptic/baselines.py`, to see what box accuracy beats 6.5.
- **Far negatives do nothing (24 Oct; full val with `infer_sweep.py --breakdown`, since `val.py` was killed for RAM beside three trainings).**

  | a5-far-neg, epoch 6 | VPQ | Object PQ 0 / 1 / 2 / 3 s | Found / bloated / unclaimed at 0 s |
  |---|---|---|---|
  | As trained | 5.7 | 7.7 / 5.9 / 4.9 / 4.0 | 13.7 / 10.1 / 3.5% |
  | `veto_refused` | 5.7 | 7.6 / 5.8 / 4.9 / 3.9 | 13.7 / 9.8 / 4.1% |
  | `fill_holes` off | 3.8 | 5.2 / 3.9 / 3.3 / 2.6 | 10.2 / 4.4 / 14.9% |

  A5 has VPQ 5.6, with 13.6% found and 10.1% bloated. The 300-sample checks per epoch were 2.7 / 3.4 / 3.2 / 3.4 / 3.5 / 3.5, against A5's 2.8 / 3.0 / 3.3 / 3.4 / 3.4. So the masks were not bloating because they never saw far points. The bloat sits in voxels near objects, where the targets already say "another object" or where the voxels are hole-filled padding. Hole filling is still worth +1.9 VPQ. Far negatives are not carried to the main model or the prototype model.
- **proto-warm's ID switches cost 0.2 VPQ** (24 Oct). It has 2077 switches (1.3% of GT tracks) against A5's 196 (0.1%): ownership is an argmax per frame, so an object's anchors can pass to another prototype between frames. Scored with every switch counted as a match, VPQ rises from 4.0 to 4.2 (A5: 5.6 → 5.6). Not worth a fix before recognition: proto-warm's gap to A5 is RQ (6.4 against 8.7), not identities.
- **The two-level inference gate is not what held m2f2l-g01 back** (`tools/panoptic/infer_sweep.py`, full val, one forward pass per sample for all settings): as trained (anchor mask ≥ 0.5, top 16 anchors) VPQ 4.9; gate off 4.1 (object PQ 6.6 → 5.6 at 0 s); threshold 0.2 or 0 (the top 16 only) 4.8.
- **A6, K = 100 queries** (25%, 6 epochs, `work_dirs/a6-k100/`): VPQ 5.4 against A5's 5.6 / 5.5 / 5.5 with K = 200; object PQ 7.3 / 5.6 / 4.7 / 3.7, AP 24.9 / 18.6 / 14.9 / 11.6 (A5 26.1 at 0 s). K = 400 and the depths follow the from-scratch run.

**Next in this line (decided 14 Oct, section 5 item 7), in this order:**
1. **WP5b rerun** (`configs/panoptic/sw-tc-pano-qobj-feat.py`, `work_dirs/qobj-feat/`) — **stopped by the watchdog after epoch 1 (15 Oct): mIoU 22.5 at 0 s**, worse than the first WP5b's 25.5 at the same point; semantic class loss 0.180 → 0.209 by step 2,500. So WP5b's drift does not come through the scene inputs but through the object anchors themselves, whose instance gradients reach every trunk layer they share with the scene anchors. Next: the same models with the trunk frozen and only the object anchors' start points and features trainable (`train_obj_anchors=True` in `SparseWorldPanoptic`; `configs/panoptic/sw-tc-pano-qhyb-frozen.py`, `sw-tc-pano-qobj-frozen.py`). Original plan: as WP5b, but with `trunk_grad_inputs=('feat',)`, the fix that stopped S3's collapse. WP5b's masks over the scene points also sent gradients into the trunk's points and semantic scores, so its −3.4 mIoU and coarse masks may share S3's cause.
2. **Hybrid, WP5c** (`models/panoptic/hybrid_head.py`, `configs/panoptic/sw-tc-pano-qhyb.py`). **First run with the trunk trainable (`work_dirs/qhyb/`) stopped by hand after epoch 1 (15 Oct):** the decoder lifts object PQ at 0 s to 3.3 on the 300 val samples (WP5b at the same point: 2.2), but the forecast slides as in WP5b (IoU 48.6 → 47.1, stuff PQ 21.3 → 19.7, semantic class loss 0.180 → 0.218). The frozen-trunk hybrid replaces it. **Frozen hybrid (`work_dirs/qhyb-frozen/`, 15 Oct): the forecast untouched, but slightly behind the tube head once S1 is scored like the other runs, and behind S2 on all the data (section 4).** Frozen WP5b (`work_dirs/qobj-frozen/`) was stopped falsely by the merged-mIoU watchdog after epoch 1 and has to be rerun. The trunk's 200 object anchors initialise a two-layer tube decoder, aiming for WP5b's object finding with the tube head's masks.
   - Query: a projection of the anchor's features, averaged over the frames.
   - Query position: from the anchor's mean point centroid.
   - Reference centres: the anchor's point centroid per frame, in place of the tube head's learned `ref_logits`.
   - Supervision: the 6 trunk-layer stages as in WP5b, plus the decoder's start and its 2 layers.
   - Tests in `tests/test_hybrid_head.py`; the tube and object-anchor heads give bit-identical outputs after the shared code moved into `TubeQueryHead._memory` / `_run_decoder` and `object_anchor_head.anchor_preds`.
   - Smoke test on real samples (14 Oct): only the new parts are missing from the released weights; 3.86M trainable parameters in the branch; 49 losses per step (9 instance stages); 2.5–2.8 s per step and 8.7 GB on a GPU shared with S3; a test step returns IDs and scores.
3. **C2 probe** (`configs/panoptic/sw-tc-pano-qprobe.py`, `work_dirs/qprobe/`) — **passed 15 Oct** (object PQ 3.0 at 0 s on the 300 samples; full val in section 4): `ObjectAnchorHead(source='scene', num_queries=600)` reads the 600 scene anchors after every trunk layer, with the trunk frozen as in S1. **Go for WP5** if its object PQ at 0 s on the first 300 val samples reaches half of S1's. Smoke test (14 Oct): 0.42M trainable parameters, 24 losses per step (6 stages), 0.7–0.8 s per step and 2.2 GB; S1 scores object PQ 4.8 at 0 s on those samples (`work_dirs/s1/quick_eval_300.log`), so the bar is 2.4.
4. **WP5** (`configs/panoptic/sw-tc-pano-q.py`, written 15 Oct): the C2 head with the trunk trainable at R2's rates, the masks' scene inputs detached except the features, the anchors' own points detached from the centre term (`detach_anchor_points`, the path that collapsed S3), and a zero-initialised embedding per anchor index (`tube_embed` in `SparseWorldHead`, 1e-4).

## 4. Experiments

Each run writes to `work_dirs/<id>/` (a copy of the config, the log and `metrics.json`). Training runs go through `tools/panoptic/train_watch.sh`, which scores every epoch on the first 300 val samples (`quick_eval.py`), stops a run below a given mIoU at 0 s, and evaluates a finished run on full val (`eval_run.sh`). `loss_trend.py` and `compare_runs.py` summarise logs and results. The 300-sample scores only decide stability; every table number comes from full val.

| ID | Experiment | Config or command | Data | Needs | Priority |
|---|---|---|---|---|---|
| E0 | Baseline reproduction | `python val.py --config configs/sw-tc.py --weights configs/sw-tc-small.pth --save-preds work_dirs/e0/preds` | val | 1 GPU | Must, Gate 1: passed (25.40 / 48.69); rerun with `--save-preds` for WP3 |
| L0 | Label validation | `python tools/panoptic/eval_panoptic.py --gt-as-pred --out work_dirs/l0/gt_vs_gt.json` | val | CPU | Must, Gate 1: passed |
| B1–B3 | Baselines | `python tools/panoptic/baselines.py {b1,b2,b3}` | val | CPU | Must, Gate 2: B1 oracle, B2 and B3 oracle done |
| S1 | Stage 1: tubes over 0–3 s, frozen trunk | `python -m torch.distributed.run --nproc_per_node 3 train.py --config configs/panoptic/sw-tc-pano-s1.py --work-dir work_dirs/s1` | 25% | 3 GPUs | Must: running since 12 Oct |
| S2 | Stage 2: S1 on all samples | same with `sw-tc-pano-s2.py --work-dir work_dirs/s2 --override load_from=work_dirs/s1/latest.pth` | full | 3 GPUs | Must, Gate 2: met 13 Oct (VPQ 6.3 vs. B2 4.8) |
| S3 | Stage 3: joint fine-tune | `configs/panoptic/sw-tc-pano-s3.py` | full | 3 GPUs (8.2 GB each, 1.22 s per step) | Must: collapsed twice (first try mIoU 27 → 6 in epoch 1; R2's rates 27 → 24 in epoch 2); third try with R4's features-only gradient intact through epoch 2, ends 15 Oct |
| R1–R4 | Joint fine-tuning recipe tests: control without instance gradients into the trunk; trunk learning rates 10× lower; instance gradients ×0.1; instance gradient through the anchor features only | `configs/panoptic/recipe/s3-recipe-{control,lowlr,gradscale,featonly}.py` | R1–R3: every 9th training sample at batch 1; R4: every 3rd at batch 3; 3,126 steps each | 1 GPU each; R4 3 GPUs | Done 14 Oct: R2 delayed the collapse only; R4 held (results below) |
| A1/B4 | Tube queries vs. per-frame queries + MinVIS association (integration plan option D, RQ2) | `configs/panoptic/ablations/a1_perframe.py` (`PerFrameQueryHead`: the tube head's decoder per frame, matched and supervised per frame; at inference frame t's queries take the IDs of frame t−1's by Hungarian on the cosine similarity of their embeddings) | 25% | 3 GPUs, about 2–3 h | Must: done 16 Oct (`work_dirs/a1-perframe/`): ahead of S1 on PQ and AP, equal on VPQ, behind on ID switches; point-budget controls queued (section 4) |
| A2 | Frozen vs. joint: S2 vs. S3 | the S2 and S3 runs | full | nothing extra | Must: unblocked 14 Oct, since S3 runs on hpcgpu10 |
| B5 | Rigid propagation of the 0 s masks: the model's 0 s instance masks keep their shape and move onto the centroid of the same ID in its own prediction for each frame (LighTROcc-style) | `python tools/panoptic/baselines.py b5 --pred-dir work_dirs/s2/preds --workers 16` | val | CPU, no training | Should: done 15 Oct on S2 (`work_dirs/baselines/b5_s2/`): per-frame masks win at every future horizon (section 4) |
| A3 | Mask targets: nearest GT vs. features at GT voxel centres | `ablations/a3_targets.py` | 25% | 1 GPU | Should |
| A4 | Things-only vs. things + stuff queries | `ablations/a4_stuff.py` | 25% | 1 GPU | Should |
| A5 | Trajectory conditioning in the branch: none (S1) vs. the trunk's MLN on the per-frame query embeddings, conditioned on each frame's `fut2cur` | `configs/panoptic/ablations/a5_traj_mln.py` (`traj_mln=True`) | 25% | 3 GPUs, about 2.5 h | Should: done 17 Oct (`work_dirs/a5-traj-mln/`): VPQ 5.6 against S1's 4.9 (section 4); LayerNorm control queued (`ablations/a5_ln_only.py`) |
| A6 | K ∈ {100, 200, 400}, depth ∈ {3, 6, 9} | `ablations/a6_*.py` | 25% | 1 GPU | Could |
| C1 | Does an anchor index follow its object from 0 s to 3 s? (WP5 check) | `python tools/panoptic/check_anchor_tubes.py` | val | 1 GPU, frozen model | Done 13 Oct: no (still dominant at 3 s: 9% static, 4% moving), so WP5b before WP5 |
| C2 | Probe: WP5's per-anchor branches on the frozen trunk | `configs/panoptic/sw-tc-pano-qprobe.py` | 25% | 3 GPUs, about 2–3 h | Should: written 14 Oct, queued; decides WP5 |
| A7 | The trunk's anchors as panoptic queries (WP5) vs. the tube head | `configs/panoptic/sw-tc-pano-q.py` | 25% | 3 GPUs, trunk trainable | Should: only on C2's go |
| A7b | Extra object anchors inside the trunk (WP5b) | `configs/panoptic/sw-tc-pano-qobj.py`; rerun `sw-tc-pano-qobj-feat.py` | 25% | 3 GPUs, trunk trainable | Should: done 14 Oct (behind S1 on PQ, ahead on AP); rerun with the features-only gradient queued after S3 |
| A7c | Hybrid: the object anchors initialise a two-layer tube decoder (WP5c) | `configs/panoptic/sw-tc-pano-qhyb.py` | 25% | 3 GPUs, trunk trainable | Should: written 14 Oct, queued after the A7b rerun |
| E1 | Main nuScenes table: B1–B5 vs. S2/S3 and the WP5 model | evaluation of the runs above | val | 1 GPU | Must |
| E1s | Two more seeds of the final model's recipe | its config with other seeds | full | 3 GPUs, about 19 h each | Must, December |
| RQ3 | Dynamic-class IoU and moving / static recall per horizon: E0 and S2 vs. S3 (and the WP5 line) | `python tools/panoptic/dynamic_iou.py work_dirs/e0 work_dirs/s2 work_dirs/s3-feat --workers 16` | val | CPU | Must |
| E2 | Waymo, final config, with OccSTQ | Waymo v1.4.3 is in `/home/datasets/waymo-1.4.3` and the repo has `loaders/waymo_occ_dataset.py`; still needs TrackOcc's `pano_voxel04` labels and Waymo info files | full | GPUs | Parked 14 Oct |

### Results so far (val, 19 Oct)
Thing PQ and AP per horizon; all rows use E0's frozen SparseWorld-TC-Small semantics except WP5b (trunk trained) and the B1 oracle. S2 meets the Gate 2 criterion (beats the non-oracle baselines on VPQ):

| Model | Object PQ 0 / 1 / 2 / 3 s | AP 0 / 1 / 2 / 3 s | VPQ | ID switches | Car PQ 0 / 3 s |
|---|---|---|---|---|---|
| **S2 + trajectory MLN: tube head, frozen trunk, all data (main model, 19 Oct)** | **8.8 / 6.7 / 5.5 / 4.5** | **31.5 / 23.3 / 18.0 / 14.2** | **6.5** | **0.0%** | **23.5 / 10.3** |
| S2: tube head, frozen trunk, all data | 8.5 / 6.5 / 5.4 / 4.3 | 30.3 / 22.3 / 16.7 / 13.1 | 6.3 | 0.2% | 22.7 / 9.6 |
| Hybrid WP5c, trunk frozen, all data (12 epochs from its 25% run) | 7.8 / 6.0 / 5.0 / 4.0 | 26.9 / 19.8 / 14.6 / 11.5 | 5.8 | 0.2% | 20.6 / 8.2 |
| S3: tube head, joint fine-tune (third attempt) | 8.6 / 6.6 / 5.5 / 4.5 | 31.6 / 23.4 / 18.0 / 14.6 | 6.4 | 0.1% | 22.7 / 9.9 |
| Control (a): S2 + 6 epochs, trunk frozen | 8.7 / 6.7 / 5.5 / 4.4 | 30.9 / 22.7 / 17.4 / 14.0 | 6.4 | 0.2% | 23.1 / 9.9 |
| S1: tube head, 25% of the data (re-scored 17 Oct at filter 0.5) | 6.8 / 5.2 / 4.3 / 3.4 | 22.9 / 17.0 / 12.7 / 10.1 | 4.9 | 0.9% | 16.3 / 6.6 |
| S1 as first scored, filter 0.8 (stale) | 5.6 / 4.1 / 3.3 / 2.6 | 13.9 / 9.8 / 6.6 / 5.0 | 4.0 | 0.1% | 13.2 / 4.6 |
| A1/B4: per-frame queries + MinVIS association, 25% of the data | 7.9 / 5.9 / 4.9 / 3.9 | 29.7 / 21.9 / 17.2 / 13.5 | 4.9 | 6.6% | 21.0 / 8.7 |
| **A5: tube head + trajectory MLN, 25% of the data** | **7.5 / 5.7 / 4.8 / 3.9** | **26.1 / 19.6 / 15.2 / 11.9** | **5.6** | 0.1% | **19.4 / 8.3** |
| A5 control: the same MLN with a constant condition (LayerNorm only), 25% | 6.7 / 5.2 / 4.4 / 3.5 | 23.4 / 17.3 / 13.4 / 10.3 | 4.9 | 0.9% | 16.5 / 6.7 |
| Mask2Former inside the trunk (m2f): instance tokens in the trunk's cycle, trunk trained at R2's rates, 25% (semantics 30.9 / 27.8 / 25.4 / 23.2, IoU 51.2 at 0 s) | 7.2 / 5.6 / 4.5 / 3.7 | 26.1 / 20.1 / 15.5 / 12.7 | 5.3 | 0.1% | 18.2 / 8.0 |
| Two-level masks inside the trunk (m2f2l-g01): anchor masks, then point masks over the top 16 anchors, a tenth of the instance gradient into the trunk, 25% (semantics 30.5 at 0 s, IoU 51.3) | 6.6 / 5.2 / 4.2 / 3.3 | 26.0 / 19.7 / 14.7 / 11.7 | 4.9 | 0.2% | 16.8 / 7.5 |
| A1 control: per-frame queries at 3,136 points per frame, 25% | 8.0 / 6.0 / 5.0 / 4.1 | 29.1 / 21.7 / 16.4 / 13.3 | 4.9 | 6.9% | 21.5 / 9.2 |
| S1 control: tube queries at 12,544 points per frame, 25% | 6.7 / 5.2 / 4.4 / 3.5 | 23.6 / 17.1 / 13.5 / 10.4 | 4.9 | 0.9% | 16.2 / 6.5 |
| WP5: the 600 scene anchors as queries, trunk trained, 25% | 5.1 / 4.1 / 3.2 / 2.5 | 16.5 / 12.6 / 8.9 / 6.9 | 3.7 | 0.8% | 15.7 / 5.6 |
| WP5b, trunk frozen, 25% | 3.8 / 3.0 / 2.6 / 2.2 | 15.5 / 11.6 / 8.7 / 6.7 | 2.9 | 0.6% | 12.2 / 4.1 |
| Hybrid WP5c, trunk frozen, 25% of the data | 6.4 / 5.0 / 4.1 / 3.2 | 20.1 / 15.3 / 11.7 / 9.5 | 4.7 | 0.4% | 16.3 / 6.4 |
| C2: the 600 scene anchors as queries, trunk frozen, 25% of the data | 4.4 / 3.5 / 3.0 / 2.5 | 14.5 / 11.2 / 9.0 / 6.9 | 3.3 | 1.1% | 14.5 / 5.9 |
| WP5b: object anchors in the trunk, 25% of the data | 3.3 / 2.8 / 2.4 / 1.9 | 15.8 / 11.9 / 9.7 / 7.5 | 2.6 | 0.4% | 6.0 / 2.7 |
| B5: S2's 0 s masks moved rigidly along S2's own displacement | 8.5 / 5.8 / 4.7 / 3.8 | 30.3 / 21.0 / 15.4 / 11.8 | 5.9 | 0.1% | 22.7 / 8.5 |
| B2: semantics + components | 7.1 / 5.0 / 3.9 / 3.1 | 20.7 / 14.2 / 10.6 / 8.0 | 4.8 | 0.7% | 17.2 / 5.6 |
| B3: constant-velocity boxes (oracle boxes) | 17.6 / 13.9 / 11.3 / 9.1 | 38.7 / 30.5 / 23.7 / 19.2 | 13.3 | 0.0% | 32.5 / 16.4 |
| B1: copy-last (oracle 0 s labels) | 100 / 44.9 / 36.3 / 31.0 | 100 / 50.9 / 41.3 / 33.5 | 55.1 | 0.4% | 100 / 30.3 |

- **The trajectory MLN's gain holds across seeds** (19 Oct). S1 at seeds 0 / 1 / 2: VPQ 4.9 / 4.9 / 5.0, object PQ at 0 s 6.8 / 6.8 / 7.0, ID switches 0.8–0.9%. A5 at seeds 0 / 1 / 2: VPQ 5.6 / 5.5 / 5.5, object PQ 7.5 / 7.4 / 7.4, ID switches 0.1%. The spread within a model is about 0.1 VPQ, so +0.6 VPQ is real (seed 2 of A5 scored 20 Oct).
- **Anchors as the instance unit fail on this trunk** (19 Oct, `tools/panoptic/anchor_id_eval.py`). An anchor's points share one class (89%) and mostly one object (85%), but an object spans about 4 anchors. With one class per thing anchor and its index as the ID, VPQ is 0.2. Even with anchors grouped perfectly into objects it is 2.8, against the tube head's 6.5. Stuff anchors must keep per-point classes: one class per stuff anchor cost stuff PQ 23 → 14 on 20 samples.
- **The trajectory MLN is the main model** (19 Oct). Trained like S2 (6 epochs on 25%, then 12 on all the data, trunk frozen; `work_dirs/s2-mln/`), it beats S2 on every instance metric with the forecast unchanged: object PQ +0.3 / +0.2 / +0.1 / +0.2, AP +1.2 / +1.0 / +1.3 / +1.1, VPQ 6.5 against 6.3, and ID switches 0.0% against 0.2%. It also edges out control (a), which trained 6 epochs longer. The gain is smaller than at 25% (VPQ +0.7 there), so the ego plan helps most when data is short; seeds 1 and 2 of S1 and A5 run from 19 Oct to check the 25% effect (`--override seed=N`, now honoured by `train.py`).
- **A perfect head on today's forecast would reach VPQ 24.7** (19 Oct, `baselines.py ub`: the main model's own voxels and classes, each voxel on a true object given that object's ID, the rest none): object PQ 30.7 / 25.5 / 21.9 / 18.9. The main model reaches about a quarter of it, losing mostly on recognition (RQ 13.7 against 39.4 at 0 s) and on small, crowded classes (pedestrian 0.9 against 15.8, barrier 8.4 against 46.6). The bound also drops every wrong voxel, which a real head must learn to do, so it is loose.
- **How voxels get their IDs matters a lot** (19 Oct). The vote gives unclaimed thing voxels, mostly the trunk's padding, a neighbour's ID. Without that (`test_cfg fill_holes=False`, `ablations/s2_mln_nofill.py`) the main model drops from VPQ 6.5 to 4.4 and object PQ 8.8 to 6.1: the points cover objects sparsely, and the filled voxels mostly belong to them.
- **S2's lead grows with the horizon.** Car PQ is 32% above B2 at 0 s and 71% above at 3 s.
- **Pedestrians stay near zero** for every non-oracle model (PQ ≤ 0.8), so AP at IoU 0.1–0.3 carries the small classes.
- **No semantic regression.** S2's mean mIoU over 1–3 s is 25.46 against E0's 25.40; IoU and stuff PQ are unchanged.
- **The frozen forecast is the ceiling.** S2 reaches about half of the B3 oracle, which uses the same frozen semantics with true boxes. Closing that gap needs the forecast itself to improve: S3 or WP5b.
- **S3 adds a little at every horizon without touching the semantics** (RQ1): AP +1.1 / +1.1 / +1.3 / +1.5, object PQ +0.1 to +0.2, stuff PQ −0.2, mean mIoU over 1–3 s 25.53 against 25.46. Part of the gain may come from 6 more epochs of branch training (section 5, item 8).
- **The hybrid does not scale with data** (17 Oct). On all the data (12 epochs from its 25% checkpoint, as S2 from S1) it falls behind S2: object PQ 7.8 / 6.0 / 5.0 / 4.0, AP 26.9 / 19.8 / 14.6 / 11.5, VPQ 5.8 against 6.3. Its two decoder layers may be too few once the data is plentiful; the tube head stays the main model.
- **S1's first full-val numbers were stale** (found 17 Oct). S1 was scored on 12 Oct with the overlap filter at 0.8 (its run backup); the default became 0.5 the same day, and S2 and every later run were scored at 0.5. Re-scored at 0.5 (`work_dirs/s1-reeval/`), S1 reaches object PQ 6.8 / 5.2 / 4.3 / 3.4, AP 22.9 / 17.0 / 12.7 / 10.1 and VPQ 4.9 (first: 5.6 / 4.1 / 3.3 / 2.6, 13.9 / 9.8 / 6.6 / 5.0, 4.0). The 25% conclusions below use the re-scored S1; the claim of 15 Oct that the frozen hybrid beats the tube head came from the stale score and is withdrawn.
- **Most of S3's gain is more branch training** (control (a), 16 Oct). S2 trained 6 more epochs with the trunk frozen reaches object PQ 8.7 / 6.7 / 5.5 / 4.4 and VPQ 6.4, S3's level; the trunk's fine-tune adds only AP +0.6 / +0.7 / +0.6 / +0.6 on top, and no object PQ or VPQ.
- **Per-frame queries win per frame, tube queries keep identities** (A1, RQ2; against the re-scored S1). With S1's setup and the same 10.2M decoder, per-frame queries with MinVIS association reach object PQ +1.1 / +0.7 / +0.6 / +0.5 and AP +6.8 / +4.9 / +4.5 / +3.4, but their IDs switch in 6.6% of GT tracks against 0.9%, so VPQ ties at 4.9. **The point budget is not the reason** (18 Oct): the mask losses sample 3,136 points per frame for the tube head but 12,544 for the per-frame head, yet the per-frame head at 3,136 (`ablations/a1_perframe_pts3136.py`) and the tube head at 12,544 (`ablations/s1_pts50176.py`) both score as before. So RQ2's answer is the query design itself: per-frame queries draw better masks per frame, tube queries keep identities, and VPQ ties.
- **The trajectory MLN helps the tube queries** (A5, 17 Oct; against the re-scored S1). The trunk's MLN on the per-frame query embeddings, conditioned on each frame's planned ego transform: object PQ +0.7 / +0.5 / +0.5 / +0.5, AP +3.2 / +2.6 / +2.5 / +1.8, VPQ 5.6 against 4.9, and fewer ID switches (0.1% against 0.9%): the best 25% model. **The gain is the ego plan's** (18 Oct): the same MLN fed a constant condition, a LayerNorm with a learned gain and bias, scores exactly like S1 (VPQ 4.9, 0.9% ID switches). Conditioning the tube queries on each frame's planned ego transform is what raises VPQ and steadies the IDs. Next: the same on all the data (`configs/panoptic/sw-tc-pano-s2-mln.py`, `work_dirs/s2-mln/`, from 18 Oct, about 19 h), against S2.
- **No anchors-as-queries variant reaches the tube head** (18 Oct). WP5 (the scene anchors as queries, trunk trained at R2's rates) gets VPQ 3.7 and costs the forecast IoU 1.1 and stuff PQ 1.6 at 0 s; frozen WP5b gets 2.9; the best is the frozen hybrid at 4.7 against S1's 4.9. The line closes with C1, these runs and the instability of joint training as its findings.
- **The hybrid does not beat the tube head** (corrected 17 Oct). Against the re-scored S1 the frozen hybrid is slightly behind at 25% (object PQ −0.4 / −0.2 / −0.2 / −0.2, VPQ 4.7 against 4.9), and behind S2 on all the data (below).
- **C2 passes its bar** (object PQ 3.0 at 0 s on the 300 samples against 2.4): on full val the frozen scene anchors reach 4.4 / 3.5 / 3.0 / 2.5 object PQ, AP above S1's at every horizon, but 1.1% ID switches, as C1 predicted. WP5 goes ahead.
- **The query merge can cost mIoU** (15 Oct). With `merge='query'` a confident query sets the class of the voxels it claims, so a weak branch lowers the panoptic output's mIoU although the trunk is unchanged: C2 ends at 29.5 against 31.1 at 0 s with identical IoU and stuff PQ. The watchdog read this merged mIoU until 15 Oct 17:20 and stopped the frozen WP5b falsely (23.6 at epoch 1). `quick_eval.py` now prints the trunk's own mIoU last (`sem_pred_trunk`, kept before the merge), and the watchdog guards that.
- **Per-frame masks beat rigid motion** (B5, 15 Oct). Moving S2's 0 s masks with fixed shape along S2's own per-instance displacement loses 0.7 / 0.7 / 0.5 object PQ and 1.3 AP at 1 / 2 / 3 s, and VPQ 6.3 → 5.9. The motion is the same in both, so the gap comes from the masks changing shape over the forecast; it shows in recognition (RQ 10.2 against 9.1 at 1 s), not in segment quality (SQ about equal). The same holds for the main model (19 Oct, `work_dirs/baselines/b5_s2-mln/`): rigid propagation loses 0.6 / 0.6 / 0.5 object PQ and VPQ 6.5 → 6.1.
- **WP5b finds objects but draws coarse masks.** Against S1 (same data and epochs) its AP is higher at every horizon (+1.9 at 0 s, +2.5 at 3 s), but its PQ is lower (3.3 against 5.6 at 0 s): its matches clear IoU 0.1–0.3 but not PQ's 0.5. Its dice loss stalled at about 2.47 after the ramp-in (tube head: about 1.85). Sharing the trunk's layers also costs 3.4 mIoU and 1.4 stuff PQ at 0 s, even at R2's rates; the semantic loss rose 0.189 → 0.223 over the 6 epochs.

### RQ3 baseline: moving objects (14 Oct)
The frozen forecast loses moving objects far faster than static ones. The table gives the share of GT object voxels (camera mask, full val) predicted with the right class or occupied at all. Moving means an annotated speed above 0.5 m/s, 42% of object voxels at 0 s. Source: `tools/panoptic/dynamic_iou.py`, results in `work_dirs/rq3/`:

| Run | Dynamic-class mIoU 0 / 1 / 2 / 3 s | Moving: right class | Static: right class | Moving: occupied | Static: occupied |
|---|---|---|---|---|---|
| E0 | 24.5 / 18.3 / 14.6 / 12.0 | 50.3 / 28.7 / 16.8 / 9.8 | 55.2 / 51.4 / 46.7 / 42.0 | 60.1 / 41.1 / 30.3 / 23.8 | 64.6 / 61.3 / 57.2 / 53.1 |
| S2 | 24.5 / 18.4 / 14.7 / 12.1 | 50.4 / 28.9 / 16.9 / 9.9 | 55.3 / 51.5 / 46.8 / 42.2 | as E0 | as E0 |
| S3 | 24.5 / 18.6 / 15.0 / 12.4 | 50.5 / 29.8 / 17.4 / 10.4 | 55.7 / 52.0 / 47.5 / 42.9 | 60.4 / 42.1 / 31.0 / 24.4 | 65.0 / 61.8 / 57.9 / 53.7 |
| S2 + trajectory MLN | 24.5 / 18.4 / 14.7 / 12.1 | 50.5 / 28.9 / 16.9 / 10.0 | 55.4 / 51.6 / 46.9 / 42.2 | as E0 | as E0 |

- **By 3 s only 9.8% of moving-object voxels keep their class** (static: 42.0%), and only 23.8% are predicted occupied at all. This is where S3 has to show a gain for RQ3.
- **S2 equals E0 on occupancy** (frozen trunk); its query-based merge adds 0.1–0.2 points of class recall.
- **S3's trunk forecasts object voxels slightly better** (15 Oct): moving objects +1.0 / +0.7 / +0.6 points occupied at 1 / 2 / 3 s, static ones +0.5 / +0.7 / +0.6. Occupancy comes from the trunk alone, so this is the forecast itself; but the gain is not specific to moving objects, and the trunk also fine-tuned on its own semantic loss. Control (b) in section 5, item 8 separates the two.

### Recipe tests R1–R3 (13 Oct)
R2 keeps the forecast intact and is the recipe for S3 and WP5b. Each test ran 3,126 steps at batch 1 from S2's final checkpoint and was scored on the first 300 val samples:

| Test | Trunk rates (forecaster / neck) | Instance gradient into the trunk | mIoU 0 / 1 / 2 / 3 s | IoU 0 s | Object PQ 0 s | VPQ | Semantic class loss, first → last 500 steps |
|---|---|---|---|---|---|---|---|
| S2's checkpoint (reference) | – | – | 27.2 / 24.0 / 21.8 / 20.0 | 48.6 | 5.3 | 3.6 | – |
| R1 control | 2e-5 / 1e-4 | none | 27.1 / 23.8 / 21.7 / 20.1 | 48.1 | 5.8 | 3.5 | 0.178 → 0.186 |
| **R2 low rates** | **2e-6 / 2e-6** | full | **27.5 / 24.2 / 22.0 / 20.1** | **49.0** | 5.2 | 3.3 | **0.175 → 0.176** |
| R3 scaled gradient | 2e-5 / 1e-4 | ×0.1 | 27.4 / 24.0 / 21.8 / 19.9 | 47.8 | 5.8 | 3.5 | 0.178 → 0.197 |
| First S3 attempt, epoch 1 | 2e-5 / 1e-4 | full | 5.8 / – / – / – | 21.2 | 0 | – | 0.182 → 0.646 (batch 3, end of epoch 1) |
| Second S3 attempt (R2's rates), epochs 1 and 2 | 2e-6 / 2e-6 | ramped over 9,000 steps | 27.2 → 24.4 / 24.0 → 21.9 / 21.9 → 20.1 / 20.1 → 18.5 | 48.5 → 46.3 | 5.2 → 3.8 | 3.8 → 2.8 | 0.177 → 0.222 (batch 3, steps 9,000–20,000) |
| **R4 features-only gradient** | 2e-5 / 1e-4 | full, through the anchor features only | 26.9 / 23.8 / 21.9 / 20.1 | 48.0 | 5.2 | 3.4 | 0.180 → 0.199 (batch 3, steps 2,501–3,000; first attempt there: 0.529) |

- **S3's own rates drift the forecast.** R1 drifts with no instance gradient at all; the instance gradient adds to it (R3); 10× lower rates remove it (R2). The original trunk was trained at 2e-4 with batch 8 and annealed to 2e-7, so a fresh AdamW at 2e-5 and 1e-4 with batch 3 is a large jump.
- **No test reproduced the collapse** within 3,126 steps at batch 1. The reruns therefore carry a watchdog that scores each epoch on the same 300 samples and stops a run below mIoU 24 at 0 s.
- **The PQ differences are noise** at 300 samples and 3,126 steps; the tests only decide stability.
- **R2 only delayed the collapse.** In S3's second attempt the semantic loss stayed flat while the instance loss ramped in, then rose faster and faster once it reached full weight, and the instance dice rose with it: both tasks degraded together, as in the first attempt.
- **Suspected cause: the branch's gradient paths into the trunk** (14 Oct). The branch reads three trunk outputs with gradient: the anchor features, the refined point positions (inside every mask logit's Gaussian term) and the per-point semantic scores. So the instance loss can move the trunk's points towards instance centres and bend its class scores, which are exactly what the Chamfer and class losses measure. On the unit-test scene the gradient into the points is about 100× the one into the features. `trunk_grad_inputs=('feat',)` detaches the points and scores (`tests/test_panoptic_head.py`); R4 tests it at the first attempt's rates, where the collapse came within 3,000 steps. **R4 confirmed it:** at the same steps the first attempt's semantic loss had jumped to 0.529 and its dice to 2.98; R4 stayed at 0.199 and 1.94, with half the gradient norm (65–75 against 148–295). Its remaining drift matches R1, which had no instance gradient at all, so S3's third attempt combines R4's detaching with R2's rates.

## 5. Open decisions and blockers
1. **GPUs.** Resolved: `hpcgpu10`'s three TITAN RTX run every training job (S3 needs 8 GB per GPU), so nothing larger is needed. On 11 Oct the four 2080 Ti cards on `hpcgpu11` were busy with another user's job, while the three TITAN RTX cards on `hpcgpu10` were idle and ran E0. Which may this project use regularly, and does stage 3 need anything larger than 24 GB?
2. **Storage for the trunk cache.** Resolved: no cache, since the frozen-trunk step is cheap. Home NFS (quota unknown) or node-local disk (`/tmp` on `hpcgpu11`: 265 GB free; `hpcgpu10`: about 395 GB), which is not persistent?
3. **PTv3 Mask2Former port.** Resolved 11 Oct: written from scratch (WP4). The 10 Oct label and metric code is in the repo now. Copy your point-cloud Mask2Former port in too, to reuse its decoder, matcher and losses in WP4, or I write new ones (the default).
4. **B3 non-oracle.** Decided 11 Oct: no LiDAR detections (input rule). B3 stays oracle-only unless a camera-only detector's boxes are added.
5. **Advisor decisions** from the integration plan still stand: Waymo via TrackOcc's labels, stuff through the semantic head, scope of the query-propagation literature, and the submission date.
6. **Which model after S2: S3 or WP5b?** Resolved: both ran (WP5b 13–14 Oct; S3 from 13 Oct). Both train the trunk, and the 3 GPUs can run only one at a time. A 157-step timing run of S3 (13 Oct) measured 1.22 s per step (S2: 0.55 s) and 8.2 GB per GPU, with 66.1M trainable parameters: 12 epochs take about 38 h, 6 epochs about 19 h. S3's loss ramp-in had no effect because the step counter came from S2's checkpoint (126,594), so the instance losses reached the trunk at full weight from the first step. Not harmless after all: with AdamW a loss weight barely changes parameters that only that loss trains (the branch), but it does change the balance in the trunk, which both losses train. Fixed 13 Oct: the ramp counts from each run's first step (`tests/test_panoptic_head.py`). WP5b still needs to be written and tested first.
7. **What next for WP5b?** Resolved 14 Oct: keep pursuing the line with the WP5b rerun, the hybrid WP5c, C2, and WP5 on C2's go (section 3). Its object anchors localise objects (higher AP than S1) but get coarse masks, and the trunk drifts even at R2's rates. Options: (a) keep it as the A7b ablation result; (b) instance gradients ×0.1 into the shared layers (`trunk_grad_scale`, config only, about 5 h), which should protect the forecast but not the masks; (c) a hybrid in which the trunk's object anchors initialise a small tube decoder (two of the tube head's layers), aiming for WP5b's AP with the tube head's masks. Note for (b): WP5b's masks over the scene points also sent gradients into the trunk's points and semantic scores, the paths that collapsed S3, so a rerun should use `trunk_grad_inputs=('feat',)` too. To decide after S3.
8. **Is S3's gain joint training or just more training?** (15 Oct) S3 also trained the branch for 6 more epochs, and the trunk on its own semantic loss. Two controls separate the effects: (a) S2 continued for 6 epochs with the trunk frozen (`sw-tc-pano-s2.py --override load_from=work_dirs/s2/epoch_12.pth total_epochs=6`, about 9 h), i.e. branch training alone; (b) S3 with `trunk_grad_scale=0` (about 19 h), i.e. the trunk's semantic fine-tune without instance supervision. S3 against (b) is the effect of instance supervision on the forecast (RQ3); (b) against (a) is the effect of the semantic fine-tune. **Decided 15 Oct: (a) only; done 16 Oct (section 4)**, queued after the frozen-trunk WP5 runs (`work_dirs/s2-plus6/`, with S3's 9,000-step loss ramp). S3 against (a) then shows what the trunk's fine-tune added, without telling instance supervision from the semantic loss.

## 6. Order of work
1. Done on 11 Oct: E0, WP1 labels and renders, WP2 metrics and evaluation, L0, B1 oracle, WP0 code.
2. Done on 11 Oct: E0 rerun with `--save-preds` on `hpcgpu10`, into `work_dirs/e0/`.
3. Done on 11 Oct: B2 and the B3 oracle from the saved predictions.
4. Done on 12 Oct: WP4 code and tests, S1 on 25%.
5. Done on 13 Oct: S2 (12 epochs, 18 h) and its evaluation, Gate 2 criterion met; check C1.
6. Done 13 Oct: WP5b code and tests. S3 started and was stopped after its first epoch collapsed the forecast.
7. Done 13 Oct: the recipe tests R1–R3, which picked R2. Done 14 Oct: WP5b (A7b) with R2's rates; S3's second attempt, stopped after epoch 2; R4. Running: S3's third attempt, until about 06:00 on 15 Oct. Written 14 Oct: the hybrid WP5c, the C2 probe, the RQ3 analysis and the experiment tools in `tools/panoptic/`. Waymo (E2) parked.
8. Plan to Gate 3 (14 Oct). The GPU runs queue on `hpcgpu10`:

| When | Work |
|---|---|
| 15 Oct | S3 full-val evaluation; S3 vs. S2 (A2, RQ1, RQ3); WP5b rerun (about 5 h) |
| 16–24 Oct | Frozen hybrid on all the data (decides the main model against S2); A1/B4; A5; WP5; frozen WP5b again |
| 25 Oct – 7 Nov | Ablations on the main model; B5 on it (B5 on S2 done 15 Oct) |
| 8–30 Nov | A5, A3, A4, A6 |
| December | Two more seeds of the final model; E1 table on full val; figures |
| January | Buffer; freeze on 5 Feb |
