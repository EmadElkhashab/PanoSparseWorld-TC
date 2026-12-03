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
| Threshold-free metric (OccSTQ) | Added 31 Oct (`tools/panoptic/panoptic_metrics.py`; TrackOcc's OccSTQ after STEP's STQ, no IoU cutoff): full val, main model 16.1 (OccAQ 9.6), best model 20.4 (13.0), the same ranking as VPQ; OccSQ reproduces mIoU exactly (section 4) |
| Visualization (Rerun) | 31 Oct: `tools/panoptic/vis_rerun.py`, in its own environment (`/home/alkhashe/envs/rerun`, rerun-sdk 0.41.0); the labels, the main model and the best model on 5 val scenes in `work_dirs/vis_rerun/` (section 4) |
| Val-like training test | Done 31 Oct, negative: the refiner trained on half the val drives scores below no refiner on the other half (6.8 / 6.0 against 7.1 / 6.1), while as many train-scene samples give 8.8 / 8.6, in every location (Boston too). The trunk's clean training outputs do not hold the refiner back |
| End-to-end designs (25%) | 1-2 Nov, against the gate VPQ > 9.5 and OccSTQ > 19.9 (r1's), section 4: step 0 (the refiner trained with the trunk) 9.5 / 20.1, design 2 (instance fields, f1) 8.5 / 18.2, design 1 (tube queries on the refined forecast, d2) 7.9 / 20.1. Both learned heads lose to r1's tuned rules on VPQ. Design 2 with the refiner detached (f2) was stopped in epoch 4: VPQ 3.8 on 300 samples against f1's 5.4 at epoch 3. The design 2 probe (the fields with a decoder of their own on step 0's frozen model) ties r1's tuned rules on the first 1000 val samples (VPQ 6.8 against 6.7; f1 6.0). Design 3's detector alone (o1): mAP 24.4 on the same samples, below its gate (30); on all the data (o1b) 33.0, and design 3 end to end (o2b, 3 Nov) 8.1 / 20.1: the best detection (AP 39.4 at 0 s) and IDs (0.1% switches), but loose masks (17.4% of the objects bloated at 0 s). Its tokens make the most objects coverable (56.3% at 0 s, step 0 50.5%), but the stuff its masks claim becomes false segments; a tighter mask threshold (0.7) adds 0.6 VPQ on the first 1000 val samples, to 6.3 against r1's tuned 6.7 |
| Benchmark | From 3 Nov: PanoBench-nuScenes (section 0). The results above are on our own Occ3D-based labels. Our code reproduces PanoBench's SparseWorld-TC baseline: forecast mIoU 22.73 / IoU 47.43 over 1-3 s against the paper's 22.8 / 47.6. On PanoBench (5 Nov): the main model VPQ 7.5 / OccSTQ 16.2; the best model 11.3 / 21.2, forecast mIoU / IoU 28.23 / 65.31 over 1-3 s (the paper's best, SparseWorld, 23.1 / 47.5) and RayPQ 12.2 / 17.0 / 20.8 at 0 s (SparseOcc 11.2 / 16.5 / 20.1) |
| Next | 6 Nov: design 3 end to end on PanoBench (o2b-pb) fails the gate on full val, VPQ 10.3 / OccSTQ 20.6 against r1's 10.9 / 20.9 (section 0, step 4). With hand rules at test time chosen on 1000 val samples (thing claims ranked by mask) it passes the VPQ half, 11.1 (held-out val 11.3, r1 11.0), and fails the OccSTQ half, 20.4. Its tokens leave forecast object voxels without an ID, and the thing claims give up the object voxels the refiner calls stuff. Lower mask thresholds add at most 0.2 OccSTQ (0.3: 11.1 / 20.6); the rest of the gap is association in Boston, not coverage. Now o3, design 3 trained to assign the voxels itself, a softmax over its tokens and no object, with no thresholds at test time (25%, from 16:40 to about 02:30 on 7 Nov, then full val; `pb_o3.sh`). At epoch 1 its masks equal o2b's, but the learned claim scores VPQ 9.2 against o2b's rule's 10.7 on the same weights: it leaves small objects without an ID. On full val (7 Nov) its learned rules fail the gate: 10.7 / 20.1, and 10.7 / 20.9 with the tokens counted together (`learned_sum`, which ties r1's OccSTQ). Its weights with o2b's thing claims by mask score VPQ 11.8 on all val, the best of any model (o2b's weights 11.3, the best model 11.4), so the assignment training improves the masks. Three more rules on its weights also fail (PanoBench's set, 7 Nov): thing claims by mask 11.6 / 20.6, the best VPQ of any model (the best model on all the data 11.3) but below r1's OccSTQ through association; at a mask threshold of 0.3 11.4 / 20.8; `learned_sum` on thing voxels 10.7 / 20.5. No design earns the all-data run, and what follows is open (section 0, step 4). Step 0 on PanoBench (e2e0-pb) ties r1, 10.8 / 20.9, as on our labels (section 0, step 3). The earlier "Next" (m2f, 19 Oct) closed at 5.3 |
| Second round of end-to-end designs | 10 Nov (section 0b): on PanoBench an object's voxels follow from its box, so the tokens' boxes should give their objects' voxels. **o3 decoded with a paint rule clears both gate values: VPQ 12.02 / OccSTQ 21.59 on PanoBench's set against r1's 10.91 / 20.89** (its own boxes add the objects without a claimed voxel, and boxes below 4 m³ complete theirs; the score chosen on every 5th val scene, confirmed on the other scenes: 12.40 / 21.71 against 11.25 / 21.10). **State on 11 Nov, 21:15:** design 4 (shape tokens) misses the gate on OccSTQ (11.56 / 20.71) and stays below o3 with the rule. Design 5 (forecast-following tokens) ended by its stop rule after epoch 2: the corrected boxes cut the centre error on val by 2.2% and 3.2% in its two variants, 15% was needed; both runs stopped, no gate verdict. Design 6's test holds on the dev scenes and on the other scenes: a second refiner stage that sees a canvas of the tokens' boxes raises the objects' IoU by 1.0 and the VPQ under perfect grouping by 1.5 to 1.7 over a stage without it. The full design (o6, tokens, refiner and canvas stage trained together) trains since 21:15 on GPU 2, with two controls: o6c (a stage without the canvas, GPU 1) and o3c (design 3 with the same one-GPU recipe, GPU 0). Evaluations follow on 12 Nov **12 Nov 18:30: design 6 (o6) passes the gate, 12.37 / 22.34 on PanoBench's set (blind-stage control 11.96 / 21.56, design 3 control 11.81 / 21.57); the best model so far.** Next: the user's motion idea (section 0b, "Motion"). 12 Nov 19:55: perfect motion of the matched tokens is worth at most +0.6 VPQ / +1.1 OccSTQ on dev (o6), mostly from moving objects; design 7 (moving tokens) on o3c (o7) and on o6 (o7b) queued on GPUs 1 and 2. 13 Nov 09:14: the seed repeat of o3c moves the scores by at most 0.23 VPQ / 0.18 OccSTQ (design 6's gain is 2 to 5 times that); o7 and o7b train (results this evening), design 6's own seed repeat starts on GPU 0. **13 Nov 18:13: design 7 (moving tokens) makes no difference on either model (o7 11.90 / 21.45, o7b 12.38 / 22.28); the motion of moving objects is limited by the speed the tokens see, not by how it is forecast.** 13 Nov 20:40: design 6's gain is the moving vehicles (found at 1 s 27.4% against 20.4%; the forecast misses 9 points fewer); a quarter of the objects at 3 s enter after 0 s and no token holds them (found 0.8% against r1's 5.0%), half of the entering vehicles were annotated 40 to 56 m away at 0 s. 14 Nov 06:30: design 6's seed repeat passes again (12.24 / 22.10); over two seeds each, design 6 is +0.43 VPQ / +0.72 OccSTQ above design 3. 14 Nov: the user approved design 6's all-data run (GPUs 0 and 2, about 40 h) and design 8 (tokens beyond the grid, out to 56 m; GPU 1). 14 Nov 14:40, on the watch's 300 samples (hints only): the all-data run is on track after one epoch (VPQ 12.8); design 8 trails design 6 after two epochs (10.9 against 12.9 and 11.2). Results: design 8 on 15 Nov about 06:00, the all-data run on 16 Nov about 02:30. **15 Nov 06:10: design 8 (tokens beyond the grid) is "no difference" by its fixed reading, in fact a trade: OccSTQ 22.61 (the highest so far) and VPQ 11.92, against design 6's mean 22.22 / 12.31; entering objects found at 3 s 2.4% against 0.9%, just under its 2.5% mark.** 15 Nov 12:05, the user: no GPU stays free. GPU 1 trains design 8's second seed (o8-s1); GPU 2 takes design 8b (the matching split: grid tokens to the grid's targets, ring tokens to the others) when o6all's training ends; GPU 0 takes design 6's third seed when o6all's evaluation ends. **16 Nov 02:30: design 6 on all the data scores 13.13 / 22.93 (trained decoding), +0.82 / +0.71 above its 25% runs and +1.8 / +1.7 above r1's recipe on all the data; forecast mIoU / IoU 29.82 / 66.06, RayPQ 13.41 / 18.66 / 22.20.** 16 Nov: DBSCAN on SparseWorld-TC's forecast (the user's baseline) 5.96 / 12.92. 17 Nov: design 6's third seed 12.31 / 22.28 (three seeds: mean 12.31 / 22.24); design 8b (split matching) 12.07 / 22.66, within design 8's seed spread; an NFS copy hang left GPU 1 idle for 27 h. **18 Nov, the supervisor's notes:** OPUS-V2's point-voxel module is our refiner's counterpart, supervised after every decoder stage; SparseWorld-TC's anchors keep their place around the car, not in the world, so anchor order does not carry objects (an anchor on an object is on the same one a second later 29-31% of the time); designs 9r (the refiner supervised inside the trunk's loop) and 9t (the tokens in lockstep with it) built and queued (9r trains since 18:15, 9t since about 21:00). **Timing (GPU to itself, batch 1, TITAN RTX): SparseWorld-TC's own parts 162 ms per sample; with its tube head 223 ms; r1 381; design 3 585; design 6 657; design 8 682** (the largest added part is the instance step after the token network, about 250 ms, half of design 6's added time). **Design 3's control on all the data: 12.73 / 22.23, so the canvas's gain holds at full scale, +0.40 / +0.70 (+0.45 / +0.75 at 25% over three seeds each); by its fixed reading it counts.** **19-20 Nov, by their fixed readings: design 9r (the refiner supervised inside the loop) 12.56 / 22.32, no difference (VPQ above the gain mark and +0.31 on the other scenes, but -0.05 on dev), with object PQ +0.44 / +0.30 at 2 / 3 s; design 9t (the tokens in lockstep) 12.15 / 22.12, no difference, lower on every split; design 8b's second seed 11.93 / 22.34, the split has no effect over two seeds.** All three GPUs stood idle from 19 Nov (GPU 1 27 h, GPU 0 16.5 h, GPU 2 9 h: nothing queued after 9r and 9t, and o6c-s1 failed beside o8b-s1's evaluation on GPU 1); from 20 Nov 09:47 the blind-stage control's seeds 1 and 2 (GPUs 0, 2) and design 9r's second seed (GPU 1). **21 Nov, the canvas ablation over three seeds per arm: design 6's whole gain over design 3 is the canvas's, +0.43 / +0.74 against the blind stage (counts by the reading fixed in `pb_o6c_seed.sh`); the second stage without the canvas adds +0.02 / +0.01 (does not count).** **21 Nov 16:10: design 9r's second seed 12.32 / 22.16; over two seeds, supervising the refiner inside the loop makes no difference (+0.13 / 0.00 against design 6's mean, mark 0.24 / 0.24), and the first seed's lead in the objects' PQ at 2 and 3 s does not repeat.** **22 Nov 02:24: design 9t's second seed 11.94 / 21.91; over two seeds, the tokens in lockstep with the loop cost VPQ (-0.26 against design 6, mark 0.21; counts), OccSTQ -0.22 (mark 0.24; does not count).** **22 Nov, the user's go-ahead: design 6's second all-data training (o6all-s1, GPUs 0 and 2 from about 09:00 on 23 Nov, result about 03:00 on 25 Nov); the token decoder runs once per sample at test time (the outputs change only within the model's own run-to-run variation on the GPU; timing at about 13:30); no feedback version for note 3.** **22 Nov 12:30: design 9r's third seed 12.46 / 22.19; over three seeds, supervising the refiner inside the loop makes no difference (+0.14 / -0.02 against design 6's mean, mark 0.24 / 0.24; VPQ +0.19 on the other scenes, -0.09 on dev).** **22 Nov 14:00: design 8's third seed 12.09 / 22.56; over three seeds design 8's trade is a result: OccSTQ +0.28 (mark 0.24, narrowly) and VPQ -0.29 (mark 0.17) against design 6, the same signs on dev and on the other scenes; the ring tokens carry the OccSTQ gain, and design 8 finds about three times as many entering objects (2.3% at 3 s against 0.8%).** 22 Nov 14:15: the token decoder run once saves 43 ms per sample in design 6 (652 -> 609 ms, 3.8 times SparseWorld-TC's 162 ms) and 57 ms in design 8 (688 -> 631). Design 6's fourth seed failed to start on GPU 1 (its script accepted GPUs 0 and 2 only); fixed and queued after the blind stage's fourth seed, which GPU 1 trains meanwhile. **23 Nov 08:45: design 9r at full loop weight (o9rw) 12.33 / 22.20, no difference by its reading (+0.02 / -0.04 against design 6's mean; -0.12 / -0.02 against 9r's three seeds); the forecast is level too, so note 3's answer for 9r is complete.** **23 Nov 08:55: design 9t's third seed 11.96 / 22.00; over three seeds the tokens in lockstep with the loop cost VPQ (-0.29 against design 6, mark 0.21, the same sign on dev and the other scenes; counts), OccSTQ -0.23 (mark 0.24; does not count); note 3's answer is complete: neither form of feedback from the loop helps. Design 6's second all-data training passed its smoke test and trains on GPUs 0 and 2 from 08:59 (result about 03:30 on 25 Nov).** 23 Nov 10:40: the blind stage's fourth seed 11.94 / 21.60, within its first three (mean of four 11.89 / 21.52); the canvas ablation is read at four seeds per arm when design 6's and design 3's fourth seeds are in (about 25 Nov). Design 8's fourth seed is queued on GPU 1 after them. 24 Nov 07:11: design 6's fourth seed 12.36 / 22.31; over four seeds design 6 is 12.32 / 22.26 (range 0.12 / 0.23, SD 0.06 / 0.10), the reference of the thesis's main table; readings already made stand. **25 Nov: the canvas ablation at four seeds per arm: the canvas +0.43 / +0.73 (counts), the stage without it +0.03 / +0.02 (does not), design 6 over design 3 +0.45 / +0.76 (counts). Design 6's second all-data run 13.29 / 23.02: the headline is 13.21 / 22.97 (mean of two, gap 0.16 / 0.08); four times the data adds +0.89 / +0.72 and the canvas at full scale +0.48 / +0.75 over o3call, both count.** 25 Nov 17:05: GPU 0 freed on the user's request (o9rw-s2 stopped at epoch 3 of 6, resumable; o6-s4 moved to GPU 2 behind o8-s4). **26 Nov: design 8's trade at four seeds a side stays a result: −0.31 VPQ (mark 0.17) / +0.25 OccSTQ (mark 0.234, 0.017 over it); 9r at full weight over two seeds has no effect (−0.01 / −0.07 against design 6).** **30 Nov: training paused (the user). Readings of the 26-27 Nov runs: design 8's trade holds at five seeds a side (−0.32 / +0.25); design 9t's VPQ loss counts at four seeds (−0.29), its OccSTQ loss does not (−0.21, mark 0.29); 9r at full weight over three seeds, no difference (0.00 / −0.03); design 6 over five seeds 12.33 / 22.26 (SD 0.05 / 0.09). Note 3 is closed.** |

## 0. PanoBench as the benchmark (3 Nov)

**Decision (3 Nov):** the thesis's reported results move to PanoBench-nuScenes.
- Paper: arXiv 2610.23537. Code: github.com/fengyi233/PanoBench (MIT). Data and weights: Hugging Face, fengyi233/PanoBench.
- The results on our own labels (`data/nuscenes/occ3d_panoptic_tc`, sections 3-4) stay as the development record.

**What PanoBench-nuScenes is** (checked against the files in `data/panobench/`):
- **Samples:** the 34,149 keyframes and nuScenes' official split (28,130 train, 6,019 val).
- **Labels:** reconstructed from semantic LiDAR, HD maps and complete object meshes (MV-SAM3D). Objects are complete, rather than the LiDAR-observed voxels of Occ3D.
- **Grid:** 200 × 200 × 16 at 0.4 m (vs_0.4), origin (-40, -40, -2.0), so z runs from -2.0 to 4.4 m (Occ3D: -1.0 to 5.4).
  - The offset is 2.5 voxels. Occ3D-grid predictions cannot be moved onto it without resampling across voxel boundaries, so models train on its grid.
- **Classes:** 1-16 are Occ3D's; free is 0; there is no 'others'.
- **Instance IDs are numbered per class, and persist within a scene.** A frame often holds two objects of different classes with the same number: 585 of 683 sampled frames do, and 25% of their IDs are shared. So an object's ID is its whole code, 1000 × class + instance (found 3 Nov; see the code below).
  - With whole codes, on 4 scenes every PanoBench object matches one nuScenes box of the same class (396 of 396), and all its voxels lie inside that box grown by 0.4 m. The objects are the boxes' meshes.
  - The objects lie on our boxes (median offset 0.10 m horizontally, 0.05 m vertically), so the frames are the same ego frames.
- **Valid mask:** a per-frame valid mask (temporal ray marching per camera) is the scoring domain. In one scene-0001 frame it covers 14.6% of the grid and half of the occupied voxels; in a training sample, 17-22%.

**Its protocol:**
- **4D forecasting (official, semantic only):**
  - Per horizon (0, 1, 2, 3 s): mIoU over the 16 classes present in the ground truth, and geometric IoU, inside each frame's own valid mask.
  - Averaged over 1-3 s.
  - Samples whose scene ends before 3 s are dropped.
- **Panoptic occupancy (official):** RayPQ@1/2/4 m, at 0 s only.
- **Panoptic forecasting:** none (the paper lists "longer-horizon 4D panoptic forecasting" as future work). Ours is the extension: VPQ, OccSTQ and PQ per horizon, on PanoBench's labels, masks and sample set.
- **Baselines on nuScenes vs_0.4:**
  - Forecasting mIoU at 1 / 2 / 3 s: SparseWorld-TC 24.9 / 22.7 / 20.8 (avg 22.8; IoU 49.2 / 47.6 / 45.9, avg 47.6); SparseWorld 25.3 / 23.1 / 21.0 (avg 23.1).
  - Panoptic RayPQ at 0 s (@1 / 2 / 4 m): SparseOcc 11.2 / 16.5 / 20.1; Panoptic-FlashOcc 3.2 / 7.0 / 10.8.
  - Semantic occupancy at 0 s (mIoU / IoU; RayIoU @1 / 2 / 4 m): SparseOcc 33.0 / 55.0 (33.7 / 41.7 / 46.5), GaussianFormer 32.6 / 66.5 (32.8 / 41.8 / 46.7), OPUS 29.9 / 50.1 (32.6 / 41.4 / 46.2), Panoptic-FlashOcc 22.6 / 47.7 (25.2 / 34.9 / 41.1).

**Their SparseWorld-TC is our trunk.**
- Their checkpoint (`sparseworldtc_nuscenes_vs_0.4.pth`, 20 epochs from nuImages weights) maps onto ours tensor for tensor: 669 tensors, no shape differences.
- Only two renames: occ_head becomes pts_bbox_head, and each decoder layer's norm_tempo becomes ln.
- Their image normalisation and test-time decoding (score 0.5, padding, 3 m centre distance) are ours.

**Code (3 Nov):**
- **Label reading:**
  - `LoadOccFromFile(label_format='panobench')` and `eval_panoptic.load_gt` read PanoBench's files in our convention (free 17).
  - `eval_panoptic.py --full-horizons` scores PanoBench's sample set.
  - `infer_sweep.py` scores against a config's `pb_root`.
  - **Both readers take the whole code (1000 × class + instance) as the ID** (3 Nov). Reading the instance number alone made two objects one whenever their numbers met, in the head's targets and in VPQ / OccSTQ. RayPQ and the forecast metric were unaffected: the first matches segments within a class, and the second has no IDs.
    - The fix came after step 2 had trained for 1.3 h and the zero-shot head had been scored, so both were redone.
    - `test_eval_panobench.py` covers it, and the two readers decode real files identically.
- **Metric:** `tools/panoptic/eval_panobench.py` is PanoBench's forecasting metric, ported from `occ4d_metric.py` and `semantic.py`. Our 'others' and free both count as its free.
- **Checkpoints:** `tools/panoptic/convert_panobench_ckpt.py` turns their weights into our trunk, alone (`work_dirs/panobench/sw-tc-pb.pth`) or inside one of our panoptic checkpoints (`--into`).
- **Config:** `configs/panobench/sw-tc-pano-s2-mln-pb.py`, the main model on PanoBench's grid, labels and trunk.
- **Tests:** `tools/panoptic/test_eval_panobench.py` (3 tests): IoUs against hand-computed values, the class mapping and the mask, the label decoding. The loader and the evaluator also decode a training sample identically.
- **Ray metrics:** `tools/panoptic/eval_raypq.py`, PanoBench's RayIoU and RayPQ (step 5). The first run compiles `lib/dvr`, which needs the env's compilers: PATH with the env's bin, CUDA_HOME, CC and CXX, as in `work_dirs/queues/pb_raypq.sh`.

**Results on PanoBench-nuScenes val (filled in as they come):**

| Model | VPQ | OccSTQ | Forecast mIoU / IoU (avg 1-3 s) | mIoU / IoU (0 s) | RayPQ @1 / 2 / 4 m (0 s) | RayIoU @1 / 2 / 4 m (0 s) |
|---|---|---|---|---|---|---|
| Their SparseWorld-TC (paper) | | | 22.8 / 47.6 | | | |
| SparseWorld (paper) | | | 23.1 / 47.5 | | | |
| Their SparseWorld-TC, our evaluation (the trunk) | | | 22.73 / 47.43 | 27.6 / 50.4 | | 29.7 / 37.3 / 42.1 |
| Our Occ3D-trained head on their trunk (zero-shot) | 0.1 | 2.1 | 22.67 / 47.43 | 27.4 / 50.4 | 4.5 / 7.7 / 10.2 | 29.7 / 37.3 / 42.1 |
| Main model: S2 + MLN head retrained (step 2) | 7.5 | 16.2 | 23.08 / 47.43 | 28.0 / 50.4 | 8.0 / 13.9 / 18.7 | 30.7 / 38.6 / 43.5 |
| r1's refiner, 25% (step 3) | 10.9 | 20.9 | 27.71 / 64.81 | 33.2 / 67.9 | 11.6 / 16.5 / 20.1 | 34.0 / 40.1 / 44.1 |
| **Best model: the refiner on all the data** | **11.3** | **21.2** | **28.23 / 65.31** | **33.7 / 68.3** | **12.2 / 17.0 / 20.8** | **34.5 / 40.6 / 44.5** |
| Design 3 end to end, 25% (o2b-pb) | 10.3 | 20.6 | 28.25 / 64.81 | 33.6 / 68.1 | 11.0 / 16.0 / 19.5 | 34.3 / 41.2 / 45.3 |
| Design 3, thing claims ranked by mask (rule chosen on 1000 val samples) | 11.1 | 20.4 | 27.92 / 65.08 | 33.3 / 68.2 | 11.7 / 16.5 / 19.8 | 34.0 / 40.1 / 44.1 |
| Step 0, 25% | 10.8 | 20.9 | 27.98 / 65.15 | 33.5 / 68.3 | 11.7 / 16.5 / 20.1 | 33.9 / 39.9 / 43.9 |
| SparseOcc (paper) | | | | 33.0 / 55.0 | 11.2 / 16.5 / 20.1 | 33.7 / 41.7 / 46.5 |
| GaussianFormer (paper) | | | | 32.6 / 66.5 | | 32.8 / 41.8 / 46.7 |
| OPUS (paper) | | | | 29.9 / 50.1 | | 32.6 / 41.4 / 46.2 |
| Panoptic-FlashOcc (paper) | | | | 22.6 / 47.7 | 3.2 / 7.0 / 10.8 | 25.2 / 34.9 / 41.1 |

- VPQ and OccSTQ are our extension, on PanoBench's labels, valid masks and sample set (`eval_panoptic.py --full-horizons`); the rest is PanoBench's protocol.
- The paper's numbers are its Tables VIII-X (nuScenes, vs_0.4). The last four rows predict only the current frame; the paper does not say which of them take past frames as input (its multi-frame methods take 8 frames, as SparseWorld-TC does).
- Our mIoU / IoU at 0 s is over all 6,019 val samples (`infer_sweep.py`'s summary), as the paper's semantic occupancy results; the forecast columns are over the 5,119 samples with every horizon in their scene.

**IDs on each model's voxels (VPQ / OccSTQ, PanoBench's sample set; `baselines.py`, CPU):** what other ID rules and two oracles make of the same forecast voxels and classes.

| Voxels | The model's own IDs | Design 3's detector boxes + the labels' rule (not an oracle) | True boxes at constant velocity (B3, oracle) | Perfect head (ub, oracle) |
|---|---|---|---|---|
| The trunk's forecast (step 2's head) | 7.5 / 16.2 | 7.5 / 14.8 | 13.9 / 17.6 | 19.4 / 20.3 |
| r1's refiner, 25% | 10.9 / 20.9 | 9.8 / 18.8 | 21.0 / 24.5 | 30.8 / 30.1 |
| Best model | 11.3 / 21.2 | 10.0 / 19.1 | 21.5 / 24.8 | 31.0 / 30.4 |

**Steps:**
1. **Reproduce their baseline with our code** (`work_dirs/queues/pb_trunk.sh`, GPU 2 after o2b's training, about 11:30 to 15:00).
   - The trunk's forecast on all of val, through `eval_panobench.py`, against their 22.8 / 47.6.
   - **Result (3 Nov, reproduced):** on the 5,119 val samples with every horizon in their scene, mIoU 24.84 / 22.63 / 20.72 at 1 / 2 / 3 s (avg 22.73; paper 24.9 / 22.7 / 20.8, avg 22.8) and IoU 49.06 / 47.47 / 45.78 (avg 47.43; paper 47.6). At 0 s: mIoU 27.56, IoU 50.70. Log: `work_dirs/panobench/s2-mln-pbtrunk/panobench_trunk.log`.
   - Small things are nearly absent from the trunk's output on these labels: IoU at 0 s for pedestrian 3.7, bicycle 2.8, traffic cone 2.8, motorcycle 8.6 (car 47.5, bus 43.3, truck 35.3).
   - Then the main model's tube head as trained on our labels, on their trunk: VPQ / OccSTQ on PanoBench, as a zero-shot reference.
   - **Zero-shot result (3 Nov; `s2-mln-pbtrunk/metrics.log`, `fullval.log`): the head does not transfer.** VPQ 0.1 and OccSTQ 2.1 (OccAQ 0.2, OccSQ 23.8) with PanoBench's whole-code IDs (2.3 before the fix); object PQ 0.1 and AP 1.4 at 0 s, with 44.4% of the objects unclaimed; stuff PQ 18.8. The head kept its Occ3D range buffer, as trained. Its queries read the trunk's anchor features, which PanoBench's retraining changed, so step 2 retrains the head.
2. **Retrain the main model's head on PanoBench** (from its Occ3D weights, 6 epochs on all the data, about 13 h on GPUs 1 and 2), and tune its options.
   - Queued 3 Nov (`work_dirs/queues/pb_s2.sh`, into `work_dirs/panobench/s2-mln-pb`): a smoke test on GPU 1 after o2b's full val, the training from about 15:00, then full val.
   - The trunk stays frozen, and the tube head's losses take every label voxel (no mask), so it learns PanoBench's complete objects; scoring stays inside the valid masks.
   - `quick_eval.py` (the per-epoch watch) now reads a config's `pb_root`; on PanoBench its mIoU equals the official one.
   - **Smoke test passed** (`work_dirs/panobench/s2-mln-pb-smoke`): 141 steps with finite losses, 3.0 GB peak, and a 5-sample prediction.
   - **Training started 3 Nov at 14:45, again at 15:50 with the fixed IDs, and a third time at 16:03** (`work_dirs/queues/pb_s2b.sh`; the earlier runs are in `s2-mln-pb-mergedids` and `s2-mln-pb-occ3drange`).
     - The third start fixes the head's range. Its range buffer (`TubeQueryHead.pc_range`) is saved in checkpoints and loads over the config's, so the starting checkpoint gave it back Occ3D's range, and its targets placed PanoBench's labels 1 m too high.
     - `convert_panobench_ckpt.py --into` now sets every range buffer outside the trunk to PanoBench's grid. `tests/test_panobench_configs.py` checks each config's starting checkpoint against the config.
     - Alone it ran at 0.67 s per step on GPUs 1 and 2 with 3.5 GB each (6 epochs in about 15.5 h). It now shares both GPUs with design 3's detector (step 4): 0.91 s per step and 3.9 GB, with no NaNs, so it ends about 14:00 on 4 Nov.
     - Sharing pays: the detector runs at 0.89 s per step (0.58 alone), so both finish in about 22 h, against 29 h one after the other. Both GPUs are at 98-99%, with 8 GB left free on GPU 2.
     - **Per epoch on the watch's 300 val samples (`s2-mln-pb/watch.log`):** VPQ 7.6 / 8.0 / 7.8 / 7.9 / 7.9 after epochs 1-5, so flat from epoch 2. Object PQ at 0 s is 9.5-10.0, stuff PQ 18.6. The head's classes lift the trunk's mIoU at 0 s from 25.6 to 26.2.
     - **Full val (4 Nov, epoch 6; `s2-mln-pb/metrics.log`, `panobench.log`, `fullval.log`): VPQ 7.5, OccSTQ 16.2** (OccAQ 10.8, OccSQ 24.3) on the 5,119 samples of PanoBench's protocol. On our labels the same model scores 6.5 / 16.1.
       - In the full-val summary (`fullval.log`, as for the zero-shot run): object PQ 10.3 / 7.8 / 6.5 / 5.4 at 0 / 1 / 2 / 3 s, AP 38.7 at 0 s, stuff PQ 18.8 (the trunk's, as zero-shot). ID switches: 30 tracks (0.0%).
       - At 0 s, 25.2% of the objects are found, 3.3% bloated, 5.3% partial, 3.3% split and 1.6% unclaimed.
       - The head's classes lift the forecast mIoU over 1-3 s from the trunk's 22.73 to 23.08 (per horizon 28.00 / 25.24 / 22.97 / 21.02); IoU stays 47.43, since the head changes no occupancy.
       - The small things stay near zero at 0 s: pedestrian IoU 4.1, bicycle 5.8, cone 5.6, motorcycle 9.0.
     - **Oracles on the same trunk forecast (CPU; `baselines.py b3` and `ub`, which now read PanoBench's grid origin from its labels and take `--full-horizons`; `s2-mln-pbtrunk/b3_trunk_fh.log`, `ub_trunk_fh.log`; on all 6,019 samples `b3_trunk.log`, `ub_trunk.log`: 14.2 / 18.2 and 19.7 / 20.9):**
       - The perfect head (ub, true IDs on the forecast's thing voxels) reaches VPQ 19.4 / OccSTQ 20.3, below our labels' 24.7: the forecast's stuff is weaker on PanoBench.
       - True boxes at constant velocity (B3) reach 13.9 / 17.6, 72% of that ceiling (54% on our labels: 13.3 of 24.7). PanoBench's objects fill their boxes, so a box rule loses less of them.
       - The retrained head reaches 39% of the ceiling (26% on ours).
     - RayPQ runs on GPU 1 beside the next training (`pb_s2b.sh`, about 3 GB per worker, which would crowd the shared GPU 2).
3. **The references for the designs' gates on PanoBench:** r1's refiner at 25% (about 4.5 h) and step 0 (about 10 h).
   - Configs (3 Nov): `configs/panobench/r1_voxel_refiner_pb.py` and `e2e0_refiner_joint_pb.py`, r1 and step 0 from the head retrained on PanoBench.
   - **Class weights** recomputed with r1's recipe, which I reconstructed: the square root of 1 / ln(1.02 + p), with p a class's share of the visible voxels (free included), over every 93rd training sample (303 files), divided by the mean. On Occ3D it gives r1's list to within 0.01.
     - On PanoBench, cars weigh 0.90 (Occ3D 1.01): complete objects give them 1.26% of the visible voxels, against 0.69%.
     - Manmade and vegetation weigh 0.89 and 0.95 (Occ3D 0.66 and 0.64): the valid mask keeps fewer of their voxels, 1.3% and 0.9% against 4.4% and 4.9%.
   - Step 0's trunk loss takes the valid masks where Occ3D's camera masks were. PanoBench's own training of SparseWorld-TC uses them the same way (all occupied voxels as target points, the mask marking the visible ones).
   - `tests/test_panobench_configs.py` builds each PanoBench config's model and checks every module's `pc_range` and every pipeline's range filter and label format. mmcv resolves a base config's range at parse time, so a module left on Occ3D's range would place its voxels 1 m too high without any error.
   - **r1 on PanoBench (4 Nov; `work_dirs/panobench/r1-pb/`: `fullval.log`, `metrics.log`, `panobench.log`, `raypq.log`): VPQ 10.9 and OccSTQ 20.9** (OccAQ 15.0, OccSQ 29.0), against 9.5 / 19.9 on our labels and step 2's 7.5 / 16.2. Trained 15:38-19:20 on GPUs 1 and 2 (0.61 s per step).
     - Per epoch on the watch's 300 samples: VPQ 9.3 / 10.0 / 10.5 / 10.3 / 10.4 / 10.7.
     - Object PQ 14.1 / 11.3 / 9.6 / 8.4, AP 44.7 / 36.7 / 30.1 / 25.9, stuff PQ 25.0 (the trunk's 18.8), 164 ID switches (0.1%). At 0 s, 29.3% of the objects are found and 6.9% bloated.
     - **PanoBench's forecasting metric: mIoU 27.71 and IoU 64.81 over 1-3 s**, against the paper's best, SparseWorld's 23.1 / 47.5 (SparseWorld-TC 22.8 / 47.6). Per horizon, mIoU 33.20 / 30.20 / 27.61 / 25.31 and IoU 68.02 / 66.24 / 64.78 / 63.41.
     - **At 0 s it matches the paper's current-frame models:** mIoU 33.2 and IoU 67.9 over all val (SparseOcc 33.0 / 55.0, GaussianFormer 32.6 / 66.5). RayPQ 11.6 / 16.5 / 20.1 (SparseOcc 11.2 / 16.5 / 20.1; things 7.8 / 12.1 / 15.7, stuff 18.0 / 23.8 / 27.5). RayIoU 34.0 / 40.1 / 44.1 (SparseOcc 33.7 / 41.7 / 46.5).
     - The small things gain most at 0 s: IoU pedestrian 8.6 (trunk 3.7), bicycle 16.1 (2.8), cone 11.1 (2.8), motorcycle 16.5 (8.6); cars 52.6 (47.5). Vegetation drops from 13.5 to 10.2.
     - **Ceilings on its voxels (`b3_det.log`, `b3.log`, `ub.log`; `work_dirs/queues/pb_b3more.sh`):** the perfect head reaches 30.8 / 30.1 (on the trunk's forecast 19.4 / 20.3) and the true boxes (B3) 21.0 / 24.5. r1's rules reach 35% of that ceiling.
     - Design 3's detector boxes with the labels' rule give 9.8 / 18.8 on these voxels, below r1's own rules: on the refined voxels, the boxes do not group better than the rules.
   - Queued (`work_dirs/queues/pb_refs.sh`) behind step 2: r1, its full val, step 0, its full val. Step 0's guard is the frozen trunk's 300-sample mIoU at 0 s minus 2, as on Occ3D (25.0 against 27.0).
   - **Step 0 on PanoBench (6 Nov; `work_dirs/panobench/e2e0-pb/`): VPQ 10.8 and OccSTQ 20.9 (OccAQ 15.0, OccSQ 29.3), r1's level, as on our labels (9.5 / 20.1 against 9.5 / 19.9).** It fails the gate (> 10.9 / > 20.9). Trained 00:53-10:00 on GPUs 1 and 2 (1.2-1.4 s per step), with the trunk intact: trunk mIoU 27.6 / 24.8 / 22.6 / 20.7 at 0-3 s, r1's run's.
     - Per epoch on the watch's 300 samples: VPQ 9.2 / 9.9 / 10.1 / 10.0 / 10.4.
     - Object PQ 14.0 / 11.2 / 9.7 / 8.5 (r1 14.1 / 11.3 / 9.6 / 8.4), AP 44.6 at 0 s, stuff PQ 25.3, 181 ID switches. Per class within 0.6 of r1's (cars 29.0 for both).
     - **Its semantics gain a little:** forecast mIoU / IoU 27.98 / 65.15 over 1-3 s (r1 27.71 / 64.81), 33.5 / 68.3 at 0 s. Design 3's refiner, trained the same way beside the object tokens, reaches 28.25, so part of that model's semantic gain comes from the tokens' classes.
     - RayPQ 11.7 / 16.5 / 20.1 (things 7.9 / 12.1 / 15.7, stuff 18.1 / 23.9 / 27.4) and RayIoU 33.9 / 39.9 / 43.9: r1's.
     - **So training the refiner with the trunk adds nothing on either benchmark;** a design's gain over r1 is its own.
4. **The designs on PanoBench at 25%,** and the best model's refiner on all the data (about 18 h).
   - **The best model on PanoBench (5 Nov; `configs/panobench/s2_refiner_pb.py`, `work_dirs/panobench/s2-refiner-pb/`): VPQ 11.3 and OccSTQ 21.2** (OccAQ 15.2, OccSQ 29.5), against 10.2 / 20.4 on our labels. r1's refiner continued for 6 epochs on all the data, 4 Nov 21:36 to 5 Nov 10:36 on GPUs 1 and 2 (0.62 s per step, then faster).
     - Per epoch on the watch's 300 samples: VPQ 10.5 / 10.6 / 10.8 / 11.0 / 11.1 / 11.1.
     - All the data adds little to r1's 25%: +0.4 VPQ, +0.3 OccSTQ, +0.5 forecast mIoU (on our labels +0.7 VPQ).
     - Object PQ 14.5 / 11.7 / 10.0 / 8.7, AP 44.7 / 36.8 / 30.4 / 26.1, stuff PQ 25.5, 173 ID switches (0.1%); at 0 s 29.8% of the objects are found and 5.8% bloated.
     - **Forecasting metric: mIoU 28.23 and IoU 65.31 over 1-3 s** (SparseWorld 23.1 / 47.5); per horizon mIoU 33.65 / 30.73 / 28.14 / 25.82 and IoU 68.46 / 66.72 / 65.29 / 63.93.
     - **At 0 s:** mIoU 33.7 and IoU 68.3 over all val. RayPQ 12.2 / 17.0 / 20.8, above SparseOcc's 11.2 / 16.5 / 20.1 at every distance (things 8.1 / 12.4 / 16.2, stuff 19.0 / 24.6 / 28.4). RayIoU 34.5 / 40.6 / 44.5 (SparseOcc 33.7 / 41.7 / 46.5, GaussianFormer 32.8 / 41.8 / 46.7): ahead at 1 m, behind at 2 and 4 m.
     - Over the forecast (`raypq_horizons.log`): RayPQ@2m 17.0 / 14.1 / 12.0 / 10.4, RayIoU@2m 40.4 / 35.6 / 31.4 / 27.8.
     - Ceilings on its voxels (`ub.log`, `b3.log`, `b3_det.log`; `work_dirs/queues/pb_s2r_more.sh`): in the ID table above. As for r1, the detector's boxes with the labels' rule (10.0) stay below the model's own IDs.
   - Design 2 with its own decoder.
   - Design 3 from o1b's detector, with the box IDs mapped to PanoBench's. PanoBench's complete objects suit its box-shaped masks better than Occ3D's partial surfaces.
     - **Box targets (3 Nov):** `gen_object_targets.py --pb-root` gives each nuScenes box its PanoBench ID by vote. Each box counts the labels' object voxels inside it (grown by 0.4 m) over the scene, and the pairs are then taken one to one.
     - Output goes to `data/panobench/object_targets/vs_0.4` (`work_dirs/queues/pb_fixids.sh`), read with `LoadOccFromFile(box_root=...)`; 2 new tests.
     - **All 34,149 keyframes (1.13 M boxes; `work_dirs/panobench/object_targets.log`):**
       - 53,397 of PanoBench's 53,528 objects get a box (99.76%), all but one of the same class, and 99.88% of their voxels lie inside it.
       - 8,834 of the 62,231 nuScenes objects get no ID: they have no voxels in any frame.
     - **o1b's detector does not transfer to PanoBench's trunk:** mAP 0.0 on the first 1000 val samples (33.0 on ours; mATE 1.26 m; `work_dirs/panobench/o1b_pbtrunk_boxes.log`). Its tokens sample the trunk's image features, which PanoBench's own training changed.
     - **So it is retrained there** (`configs/panobench/o1b_object_tokens_det_pb.py`, `work_dirs/queues/o1b_pb.sh`), from o1b's tokens with their range reset, 6 epochs on all the data. It runs beside step 2 on GPUs 1 and 2 (both trunks frozen, about 5 GB per GPU each, which leaves 9 GB free on the shared GPU 2), then mAP on the first 1000 val samples against the gate (30).
     - **Retrained, it meets the gate (4 Nov; `work_dirs/panobench/o1b-pb/eval_boxes_e*.log`):** mAP 33.8 / 35.0 / 35.7 after epochs 4 / 5 / 6 (o1b on ours 33.0), mATE 0.86 m, future centre errors 1.11 / 1.49 / 1.92 m at 1 / 2 / 3 s (o1b 1.14 / 1.54 / 1.99).
     - **On all of val it scores mAP 29.5 over the 10 classes** (`eval_boxes_all.log`, `work_dirs/queues/pb_b3det.sh`; boxes saved in `boxes_val.pkl`). The gate's first 1000 samples hold no trailer in range; trailers score 8.7 and construction vehicles 10.8, and the other 9 classes average 31.9. Cars 52.8, cones 42.9, barriers 42.1, pedestrians 31.1. mATE 0.83 m, future centre errors 1.14 / 1.58 / 2.03 m.
     - **Its boxes with the labels' rule give the main model's VPQ (4 Nov; `baselines.py b3 --pred-boxes`, new, with a test; `s2-mln-pbtrunk/b3_det.log`):** a non-oracle box baseline. Each token's 0 s box and its own forecast boxes (score ≥ 0.3, existence ≥ 0.5, the head's defaults) are moved into each frame's ego frame, and the trunk's forecast thing voxels take the ID of the box they fall in, as in B3.
       - VPQ 7.5 and OccSTQ 14.8 (OccAQ 9.1), against the retrained tube head's 7.5 / 16.2 on the same forecast. Object PQ 9.9 / 7.6 / 6.5 / 5.6 (the head 10.3 / 7.8 / 6.5 / 5.4), AP 36.1 at 0 s, 11 ID switches.
       - So a camera detector and a fixed rule already match the learned head's VPQ, and lose on OccSTQ, which weighs voxels: the boxes miss more of the objects. On our labels, simulated typical camera-detector errors had taken B3 from 13.3 to 2.9 (27 Oct; idea 4 was dropped on it); on PanoBench, a real detector's take it from 13.9 to 7.5.
       - **The score threshold trades OccSTQ for VPQ** (first 1000 val samples of the protocol's set, `b3_det_sweep_1000.log`): 0.2 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7 give VPQ 6.7 / 7.2 / 7.5 / 7.7 / 7.7 / 7.6 and OccSTQ 11.3 / 11.3 / 11.2 / 10.9 / 10.7 / 10.5. On the same samples the tube head scores 6.6 / 12.3, so the box rule leads on VPQ there and the head on OccSTQ, at any threshold. The full-val numbers above keep the default.
       - Design 3's learned masks (o2b-pb) have to beat this rule with the same tokens.
     - **Design 3 end to end on PanoBench** (`configs/panobench/o2b_object_tokens_pb.py`): o2b's recipe from this detector, 25%, 6 epochs, with step 0's guard on the trunk. It needs about 13.5 GB per GPU (o2b on ours), too much beside another job on the shared GPU 2. So it runs alone in `pb_refs.sh`, after the best model and before step 0. Then its claim thresholds on the first 1000 val samples (`work_dirs/queues/pb_o2b_sweep.sh`, GPU 1 beside step 0's training: mask 0.5 to 0.9, score 0.3 and 0.5), with r1 and the best model on the same samples.
       - **Result (6 Nov; `work_dirs/panobench/o2b-pb/`): it fails the gate, by less than on our labels.** VPQ 10.3 and OccSTQ 20.6 (OccAQ 14.4, OccSQ 29.5), against r1's 10.9 / 20.9 (OccAQ 15.0, OccSQ 29.0). On our labels it was 8.1 against 9.5.
         - **The same pattern as on our labels.** It has the best detection (AP 47.8 / 37.5 at 0 / 1 s; r1 44.7 / 36.7) and the fewest ID switches (42; r1 164). But its masks are loose: 11.0% of the objects are bloated at 0 s (r1 6.9%), and there are 50.3 off-object false positives per 100 objects (r1 27.1). Object PQ 13.6 / 10.5 / 9.1 / 7.7 (r1 14.1 / 11.3 / 9.6 / 8.4).
         - **Its refiner, trained with the trunk, forecasts semantics better than r1's:** forecast mIoU 28.25 over 1-3 s (r1 27.71, the best model on all the data 28.23) at the same IoU (64.81), and RayIoU 34.3 / 41.2 / 45.3 (r1 34.0 / 40.1 / 44.1; best model 34.5 / 40.6 / 44.5). Step 0 tells whether that comes from the joint training. Stuff PQ is r1's (25.0).
         - RayPQ 11.0 / 16.0 / 19.5: things 6.9 / 11.5 / 15.0 (r1 7.8 / 12.1 / 15.7), stuff r1's (18.0 / 23.6 / 27.0).
         - The trunk is intact: trunk mIoU 27.5 / 24.8 / 22.6 / 20.7 at 0-3 s (r1's run 27.6 / 24.9 / 22.6 / 20.7).
         - **The watch's 300 samples misled, as on our labels: they are 8 scenes of one Singapore district (one-north).** After epoch 6 they gave VPQ 12.5 against r1's 10.7; on full val it is 10.3 against 10.9, and over all of one-north 10.2 against 10.1 (below). On our labels, o2b had led step 0 there too (VPQ 6.8 after epoch 6; step 0 6.3 after epoch 5) and lost on full val (8.1 against 9.5). The watch stays the trunk's guard; designs are compared on full val only.
         - **By location, design 3 loses in Boston, which holds half of val, and is level or ahead in Singapore** (the saved full-val predictions scored on each location's whole drives, PanoBench's sample set; VPQ / OccSTQ):

           | Location (protocol samples) | r1's refiner, 25% | Best model | Design 3, 25% |
           |---|---|---|---|
           | Boston Seaport (2,628) | 12.1 / 23.1 | 12.3 / 23.5 | 10.8 / 22.3 |
           | Singapore one-north (1,189; 9 classes) | 10.1 / 16.0 | 10.5 / 16.3 | 10.2 / 16.7 |
           | Singapore Queenstown (790; 9 classes) | 6.0 / 16.6 | 6.5 / 16.8 | 7.7 / 17.1 |
           | Singapore Holland Village, the night drive (512; 7 classes) | 4.7 / 13.1 | 4.7 / 12.5 | 4.6 / 13.9 |
           | The watch: the first 300 val samples (all one-north; 9 classes) | 10.8 / 16.4 | 11.2 / 16.9 | 12.7 / 17.7 |
           | The sweep: the first 1000 (52% Boston, 48% one-north) | 9.6 / 16.0 | 10.1 / 16.4 | 9.7 / 16.6 |

           - **VPQ here averages the same classes for every model: those with ground truth in the subset.** A class without any still scores 0 for a model that predicts it. r1 predicts trailers in one-north, where there are none, and design 3 does not; counted that way, r1's one-north VPQ is 9.1 against design 3's 10.2, and Queenstown's 5.4 against 7.7. On full val every class has ground truth, so the full-val numbers are unaffected.
           - **In Boston, design 3's detection still leads** (AP 51.6 at 0 s, r1 49.3), but its object PQ trails at every horizon: 14.0 / 10.9 / 9.7 / 8.4 against 15.4 / 12.6 / 10.7 / 9.6. Per class: car 27.6 against 31.2, construction vehicle 9.7 against 12.4, bicycle 1.6 against 4.1, motorcycle 2.6 against 4.6, bus 25.6 against 27.3.
           - **In Boston, its masks merge neighbours** (`error_breakdown.py` at 0 s): it finds 52.2% of the cars (r1 58.2%), with 8.0% merged into a neighbour's ID (r1 4.9%) and 5.0% unclaimed (3.1%). For barriers, 16.7% are merged (r1 9.6%). In one-north it finds cars as r1 does (53.7%, r1 54.7%; merged 7.4%, r1 8.8%).
           - **In Queenstown it leads through rare classes:** construction vehicles 8.3 against 0.0 and traffic cones 4.6 against 0.4; cars are level (22.2).
           - **Over all of val, per class:** car 26.3 against r1's 29.0, construction vehicle 9.2 against 11.2, bus 23.9 against 24.7. It gains only on the classes the forecast rarely covers: pedestrian 0.7 against 0.2, traffic cone 0.7 against 0.4.
           - The model takes no location input; these are split checks of one model.
       - **Its claims (6 Nov; `work_dirs/queues/pb_o2b_sweep2.sh`, which replaces `pb_o2b_sweep.sh`):** the thresholds above, plus claims limited to the voxels the refiner labels as things (`claim='thing'` in the head's test_cfg, new, with a test; the default 'any' is how it trained). The tokens' claims of stuff voxels are what bloat its masks.
         - **Result (first 1000 val samples, `o2b-pb/sweep_1000.log`; infer_sweep's VPQ over all 1000): no setting closes the gap.** As trained 9.8, on the same samples r1 9.6 and the best model 10.1.
         - Mask thresholds 0.6 / 0.7 / 0.8 / 0.9 give 9.9 / 9.7 / 8.5 / 6.5: bloated objects at 0 s fall from 12.4% to 9.2 / 5.7 / 2.8 / 0.8%, but unclaimed ones rise from 4.1% to 7.0 / 12.3 / 21.5 / 30.8%. On our labels, 0.7 had added 0.6. A score threshold of 0.5 gives 9.9 with mask 0.7 and 8.8 with 0.8.
         - **Thing claims give 10.0:** bloated objects 5.8% (r1 7.3%) and off-object false positives 37.2 per 100 objects (as trained 64.1, r1 26.2), at no cost in unclaimed objects (4.1%). With mask 0.6 / 0.7: 9.9 / 9.7.
         - So the stuff claims cost about 0.2 VPQ, while the full-val gap is 0.6 and lies in Boston's merged neighbours, which thing claims do not touch.
       - **Ranking a voxel's tokens by mask probability alone (6 Nov; `rank='mask'`, new, with a test; as trained, score × probability; `work_dirs/queues/pb_o2b_claim.sh`):** when a confident token's mask reaches over a less confident neighbour's object, score × probability gives the neighbour's voxels to the confident token. On GPU 2 once step 0's training ends: first `{"claim": "thing"}`, `{"claim": "thing", "rank": "mask"}` and `{"rank": "mask"}` on the first 1000 val samples (`o2b-pb/sweep_rank_1000.log`), then full val with the best of the three (`work_dirs/panobench/o2b-pb-claim/`). The setting is chosen on 1000 val samples that full val includes, so the full-val number is slightly optimistic.
         - **Result on the 1000 samples (`sweep_rank_1000.log`): ranking by mask probability adds 0.3 to thing claims, VPQ 10.3**, against 9.8 as trained, r1's 9.6 and the best model's 10.1. Alone it gives 10.2.
         - With both, more objects are found at 0 s (20.9% against 19.0% with thing claims alone; r1 18.7%) and fewer bloated (4.8% against 5.8%). Splits rise (5.8% against 4.2%), and so do ID switches (22 against 2): a voxel can now change hands between tokens over time. Object PQ 14.8 / 10.4 / 8.4 / 6.5 (r1 14.0 / 9.8 / 7.8 / 6.0).
         - Full val with `{"claim": "thing", "rank": "mask"}` runs from 09:56 on GPU 2 (`o2b-pb-claim/`).
       - **Full val with thing claims ranked by mask (6 Nov; `work_dirs/panobench/o2b-pb-claim/`): VPQ 11.1 and OccSTQ 20.4** (OccAQ 14.3, OccSQ 29.2). VPQ rises 0.8 over the head as trained and passes r1's 10.9 (the best model, on all the data, 11.3), but OccSTQ falls 0.2 and stays below r1's 20.9. **So it passes the VPQ half of the gate and fails the OccSTQ half.**
         - Object PQ 14.7 / 11.5 / 9.7 / 8.3 (r1 14.1 / 11.3 / 9.6 / 8.4), AP 47.7 / 37.1 / 29.1 / 23.3. At 0 s it finds 31.3% of the objects (r1 29.3%, the best model 29.8%) and bloats 4.6% (r1 6.9%), with 33.6 off-object false positives per 100 objects (r1 27.1). Splits rise to 5.0% (r1 3.7%), and ID switches to 143 (as trained 42; r1 164).
         - **The VPQ lead holds on the val samples the rule was not chosen on** (val after the first 1000: 4,269 of the protocol's samples): VPQ 11.3 against r1's 11.0, step 0's 11.0 and the best model's 11.3 (as trained 10.5). OccSTQ 20.8 against 21.3 / 21.3 / 21.6 (as trained 20.9).
         - **By location (same classes for every model, as above): Boston 12.0 (r1 12.1, as trained 10.8), one-north 10.8 (10.1), Queenstown 7.3 (6.0), Holland Village 5.6 (4.7).** OccSTQ trails in Boston (22.4 against 23.1) and is level elsewhere (16.2 / 16.5 / 13.1 against 16.0 / 16.6 / 13.1).
         - **The new rule mends Boston's merges: cars 30.3 against r1's 29.0** (as trained 26.3; the best model 29.8), barriers 8.2 (6.9), trucks 22.6 (21.4), buses 25.1 (24.7). It still loses on construction vehicles (9.9 against 11.2), trailers (8.8 against 9.6) and bicycles (2.1 against 2.9).
         - **OccSTQ trails on association:** OccAQ 14.3 against r1's 15.0 (as trained 14.4), while OccSQ is level (29.2 against 29.0). OccAQ weighs voxels, so the large objects count most, and two of the three classes it still loses are the largest. Unlike VPQ, it also counts an object's voxels left without an ID.
         - **As trained, design 3 led r1 on OccSTQ everywhere but Boston; the thing claims gave that up** (`pb_loc_table.py` on the per-location scores, 6 Nov).
           - OccSTQ in one-north / Queenstown / Holland Village, as trained against with thing claims: 16.7 / 17.1 / 13.9 against 16.2 / 16.5 / 13.1 (r1 16.0 / 16.6 / 13.1). OccAQ falls the same way: 10.2 / 12.6 / 12.7 against 9.6 / 12.1 / 12.0.
           - As trained, its tokens also gave IDs to the object voxels the refiner called stuff. 60.8% of the object voxels carry their object's main ID at 0 s, against 57.3% with thing claims (the voxel_assoc table below).
           - So the full-val OccSTQ gap as trained is Boston's alone (22.3 against r1's 23.1). A lower mask threshold can only label the thing voxels the tokens leave; the stuff voxels on objects need the stuff claims back, which bloat the masks.
         - **The semantic metrics lose what the stuff claims gave them:** forecast mIoU / IoU 27.92 / 65.08 (as trained 28.25 / 64.81), RayIoU 34.0 / 40.1 / 44.1 (as trained 34.3 / 41.2 / 45.3). As trained, the stuff voxels the tokens took got their object's class, which helped these metrics while it made false segments.
         - RayPQ 11.7 / 16.5 / 19.8 (things 7.8 / 12.0 / 15.1, stuff 18.3 / 23.9 / 27.5), r1's level (11.6 / 16.5 / 20.1).
         - **Why OccAQ trails: its tokens leave forecast object voxels without an ID** (`tools/panoptic/analysis/voxel_assoc.py`, new; object voxels inside the valid masks, every 5th val sample with all horizons, at 0 / 1 / 2 / 3 s):

           | | r1's refiner | Best model | Design 3 as trained | Design 3, thing claims ranked by mask |
           |---|---|---|---|---|
           | Object voxels without an ID | 3.4 / 3.3 / 3.6 / 3.9% | 3.8 / 3.7 / 4.0 / 4.2% | 6.0 / 8.3 / 10.8 / 12.8% | 5.5 / 7.8 / 10.3 / 12.4% |
           | Object voxels with the ID that covers most of the object | 59.1 / 51.3 / 44.9 / 39.5% | 58.9 / 51.3 / 44.8 / 39.4% | 60.8 / 51.2 / 42.8 / 35.6% | 57.3 / 47.7 / 39.6 / 32.6% |
           | ID voxels on their main object | 61.7 / 55.8 / 52.3 / 49.9% | 63.2 / 57.7 / 54.1 / 51.7% | 57.8 / 52.3 / 49.1 / 47.5% | 65.1 / 60.0 / 57.5 / 56.8% |

           - The models forecast as many of the object voxels as things (66.7-70.9% at 0 s, 47.2-51.2% at 3 s). r1's rules give nearly all of them an ID, while a quarter of design 3's go without one at 3 s: its forecast boxes (centre errors 1.1-2.0 m at 1-3 s) and existence scores do not follow the refiner's forecast voxels.
           - Its IDs are the purest: 56.8% of their voxels lie on their main object at 3 s (r1 49.9%). VPQ, which needs an IoU above 0.5, gains from that; OccAQ counts every unlabelled object voxel against it.
         - **Lower mask thresholds with thing claims** (6 Nov; `work_dirs/queues/pb_o2b_low.sh`, GPUs 1 and 2): 0.5 to 0.0, and existence thresholds 0.3 and 0.1, on the first 1000 val samples, with r1 and the best model on the same samples. infer_sweep's RESULT now also gives OccSTQ. With thing claims, a lower threshold can only label more thing voxels, not stuff.
           - **Result (`o2b-pb/sweep_low_a_1000.log`, `sweep_low_b_1000.log`; infer_sweep's metrics over all 1000 samples): lower thresholds label the unclaimed voxels but add little OccSTQ.**

             | First 1000 val samples | VPQ | OccSTQ (OccAQ, OccSQ) | Objects at 0 s: unclaimed / bloated |
             |---|---|---|---|
             | r1's refiner (`r1-pb/sweep_stq_1000.log`) | 9.6 | 16.3 (9.7, 27.3) | 3.2 / 7.3% |
             | Best model (`s2-refiner-pb/sweep_stq_1000.log`) | 10.1 | 16.7 (9.9, 27.9) | 3.4 / 6.5% |
             | Design 3, thing claims ranked by mask, mask_thr 0.5 | 10.3 | 16.4 (9.8, 27.6) | 3.4 / 4.8% |
             | mask_thr 0.4 | 10.4 | 16.6 (9.9, 27.6) | 2.4 / 5.5% |
             | mask_thr 0.3 | 10.3 | 16.7 (10.0, 27.6) | 1.9 / 6.0% |
             | mask_thr 0.2 | 10.3 | 16.7 (10.1, 27.6) | 1.4 / 6.3% |
             | mask_thr 0.1 | 10.2 | 16.7 (10.1, 27.6) | 1.2 / 6.4% |
             | mask_thr 0.0 (every thing voxel to a kept token) | 9.6 | 16.7 (10.3, 27.0) | 0.0 / 6.9% |

             - Existence thresholds 0.3 and 0.1 (with mask 0.3) change nothing at this precision.
             - **This subset cannot settle the gate:** at 0.5, design 3 already leads r1 on both metrics here (10.3 / 16.4 against 9.6 / 16.3), but trails on OccSTQ over full val. The subset is mostly Singapore, and the full-val gap lies in Boston.
             - Labelling every thing voxel raises OccAQ by 0.5 but costs OccSQ 0.6 (the token's class replaces the refiner's on every voxel it takes) and VPQ 0.7. Down to 0.2, VPQ holds.
             - If full val gains as this subset did (OccSTQ +1.8%), 0.3 gives about 20.8, still below r1's 20.9. Boston, where the unlabelled voxels concentrate, may gain more.
           - **Full val with mask_thr 0.3 (GPU 1, `work_dirs/panobench/o2b-pb-thr03/`) and 0.0 (GPU 2, `o2b-pb-thr00/`)**, from 13:51 on 6 Nov (`work_dirs/queues/pb_o2b_thr.sh`, about 2.5 h). Each then gets the held-out val (after the first 1000; 0.3 is chosen on the first 1000 as the lowest threshold before VPQ falls) and the per-location split. 0.0 is the bound on what labelling the unclaimed voxels can give.
             - **Result: no threshold passes the OccSTQ half.** 0.3 adds 0.2 OccSTQ and keeps VPQ. Labelling every thing voxel (0.0) lifts OccAQ to r1's level but costs OccSQ and VPQ: the far tokens' classes replace the refiner's.

               | Full val (protocol set) | VPQ | OccSTQ (OccAQ, OccSQ) | Forecast mIoU / IoU | RayPQ 1 / 2 / 4 m |
               |---|---|---|---|---|
               | r1's refiner | 10.9 | 20.9 (15.0, 29.0) | 27.71 / 64.81 | 11.6 / 16.5 / 20.1 |
               | Thing claims ranked by mask, mask_thr 0.5 (`o2b-pb-claim/`) | 11.1 | 20.4 (14.3, 29.2) | 27.92 / 65.08 | 11.7 / 16.5 / 19.8 |
               | mask_thr 0.3 (`o2b-pb-thr03/`) | 11.1 | 20.6 (14.6, 29.2) | 27.93 / 65.08 | 11.8 / 16.5 / 19.9 |
               | mask_thr 0.0 (`o2b-pb-thr00/`) | 10.3 | 20.5 (14.9, 28.3) | 26.96 / 65.08 | 11.7 / 16.4 / 19.8 |

             - On the held-out val (after the first 1000), 0.3 gives 11.3 / 21.1 (r1 11.0 / 21.3, the best model 11.3 / 21.6), and 0.0 gives 10.5 / 21.0.
             - **By location, 0.3 leads r1 on OccSTQ in all three Singapore districts again** (16.4 / 16.8 / 13.2 against 16.0 / 16.6 / 13.1) **and trails only in Boston**: 22.6 against 23.1, with OccAQ 17.0 against 17.9. Even 0.0 reaches only 17.3 there.
             - **So Boston's OccAQ gap is association, not coverage.** Labelling every thing voxel leaves it at 17.3 against r1's 17.9. As trained, when the tokens also took the voxels the refiner calls stuff, it was 16.5, so those voxels (which decide the Singapore districts, above) are not Boston's gap either. What remains is how its IDs divide the voxels between neighbouring objects: in Boston its tokens merge neighbours (above). Design 3 with the hand rules stops here: 11.1 / 20.6 at best, VPQ above r1 and OccSTQ below.
       - **Design 3 with a learned voxel assignment (o3, 6 Nov; `configs/panobench/o3_object_tokens_assign_pb.py`).** The hand rules patch a mismatch. The masks train alone (BCE and dice of the matched tokens), so three things never train: the unmatched tokens' masks, the competition between tokens, and the decision to claim a voxel at all. Yet at test time every kept token competes for every voxel.
         - **o3 also trains a voxel's owner:** a softmax over every token's mask logit and no object (`void_logit` on the voxel's embedding), with cross-entropy against its object's matched token or no object (`ObjectTokenHead._assign_loss`, `assign_weight` 2.0).
           - It trains on the masks' sampled points, at most 4,096 per frame. Objects no token is matched to are left out.
           - At test time each occupied voxel goes to its most probable owner (`claim='learned'`), with no thresholds.
           - Otherwise o2b-pb's recipe: the same start (o1b-pb), 25% of the data, 6 epochs.
         - **What it targets:**
           - The off-object false positives (33.6 per 100 objects, r1 27.1) and splits (5.0%, r1 3.7%), from tokens whose masks never trained.
           - The object voxels left without an ID (12.4% at 3 s), from the fixed 0.5 cutoff.
           - The object voxels the refiner calls stuff, which thing claims give up.
         - **Tests (`tests/test_object_token_head.py`, 11 of 11 pass):**
           - The target rule.
           - On the toy scene with a duplicate token on the parked car, and the car's lower layer called road by the refiner: after training, each object keeps one ID in every frame and the road stays unclaimed. The duplicate takes nothing, and the car's "road" voxels get its ID and class.
           - Untrained, the learned claim takes nothing there. o2b's recipe with `claim='any'` also solves this toy (`scratchpad/assign_toy_check.py`), so only real data can tell them apart.
         - **Smoke test** (GPU 1, from o2b-pb's weights with a new void head): finite losses (the assignment's 0.5-1.5), 13.5 GB as o2b, 1.9 s per step. Untrained, the void head lets the tokens claim 19% of the voxels at 0 s, with 327 IDs.
         - **Queued (`work_dirs/queues/pb_o3.sh`):** 25%, 6 epochs on GPUs 1 and 2 once the threshold runs end (about 16:30), with design 3's trunk guard (23.6). Then full val with the learned claim and, on the same forward passes, o2b's best hand rule on this model, to tell the training from the decoding. Results about 06:00 on 7 Nov.
         - **Epoch 1 (the watch's 300 val samples):** VPQ 9.2, against o2b-pb's 10.8 at epoch 1. The trunk is unchanged (mIoU 25.6 at 0 s), and the mask and dice losses follow o2b's. Decoded three ways on the same forward passes (`scratchpad/o3_ep1_decode.log`):

           | Claim, on o3's epoch 1 | VPQ | OccSTQ (AQ, SQ) | Things' PQ at 0 s | Found | Bloated | Unclaimed | Split | False positives on / off objects | mIoU at 0 s |
           |---|---|---|---|---|---|---|---|---|---|
           | Learned | 9.2 | 14.1 (8.2, 24.0) | 10.8 | 19.3% | 0.7% | 10.7% | 5.4% | 28.1 / 24.3 | 28.8 |
           | Any, by score (o2b as trained) | 10.7 | 16.0 (10.1, 25.4) | 13.0 | 17.8% | 13.3% | 4.6% | 4.4% | 14.5 / 63.8 | 30.2 |
           | Thing, by mask | 10.4 | 14.3 (8.6, 23.8) | 12.6 | 18.1% | 4.2% | 4.3% | 5.6% | 23.0 / 33.7 | 28.4 |

           - **The masks are not the problem.** With o2b's rule, o3's epoch 1 scores as o2b's (10.7 against 10.8, mIoU 30.2 in both), so the assignment loss leaves the masks as they were. The learned claim is what loses.
           - **What it gains and loses:** it finds the most objects, almost never bloats one (0.7% against 13.3%), and cuts the off-object false positives from 63.8 to 24.3 per 100 objects. But it leaves 10.7% of the objects without an ID (4.6%), and its mIoU loses the small classes: bicycle 15.9 → 7.1 and traffic cone 11.0 → 2.2 (o2b's epoch 1: 15.9 and 11.0). VPQ averages over classes, so these losses outweigh the gains.
           - **A possible reason, not yet checked:** the cross-entropy calibrates each voxel's most probable owner. Around a small object most refined voxels are not the object's, so no object can win there even where the token's own mask passes 0.5.
           - **A second learned rule (`claim='learned_sum'`, 6 Nov):** a voxel gets an owner when no object's probability is below one half, that is, below the tokens' together, which is the event the cross-entropy calibrates. The owner is then the most probable token. It claims every voxel `learned` claims, plus those where tokens that share an object each fall below no object. The toy test passes for both rules. It is decoded on epoch 2 beside the other three (about 20:35).
         - **Epoch 2 (the same 300 samples), four rules on the same forward passes (`scratchpad/o3_ep2_decode.log`):**

           | Claim, on o3's epoch 2 | VPQ | OccSTQ (AQ, SQ) | Things' PQ at 0 s | Found | Bloated | Unclaimed | Split | False positives on / off objects | mIoU at 0 s |
           |---|---|---|---|---|---|---|---|---|---|
           | Learned | 11.1 | 15.7 (9.1, 27.0) | 12.8 | 20.8% | 1.3% | 12.8% | 4.9% | 25.0 / 27.5 | 30.6 |
           | Learned, tokens together (`learned_sum`) | 11.0 | 16.9 (10.5, 27.1) | 12.6 | 21.8% | 3.7% | 6.9% | 7.1% | 28.2 / 51.1 | 30.7 |
           | Any, by score (o2b as trained) | 10.9 | 17.4 (11.0, 27.4) | 12.4 | 17.9% | 13.5% | 3.3% | 5.5% | 15.0 / 73.3 | 30.5 |
           | Thing, by mask | 11.3 | 16.6 (10.3, 26.9) | 13.3 | 20.4% | 4.9% | 2.7% | 7.5% | 24.9 / 42.8 | 30.4 |

           - **The learned claim caught up in one epoch:** VPQ 9.2 → 11.1, against o2b-pb's 11.0 at epoch 2, and mIoU 28.8 → 30.6.
           - **No rule leads on both metrics.** The more a rule claims, the higher its OccSTQ and the lower its VPQ. The as-trained rule leaves the fewest objects unclaimed (3.3%) and has the best OccSTQ; the learned claim leaves the most (12.8%) and has the worst.
           - **Why coverage pays in OccSTQ:** OccAQ scores each true track by the voxels its IDs cover, each weighted by its IoU (`panoptic_metrics.py`). An object half covered counts 0.25, and one bloated to twice its size counts 0.5. VPQ's matching at IoU 0.5 punishes the bloat instead.
           - **`learned_sum` sits between them:** it halves the learned claim's unclaimed objects and gains 1.2 OccSTQ for 0.1 VPQ.
           - **Queued (`work_dirs/queues/pb_o3_sum.sh`):** full val of `learned_sum` (saved and scored as the others) and, on the same forward passes, of the as-trained rule. It runs on GPU 2 beside `pb_o3.sh`'s on GPU 1, once training ends, so full val scores all four rules on o3's epoch 6.
         - **Training ended at 02:45 on 7 Nov.** On the watch, with the learned claim, VPQ by epoch is 9.2 / 11.1 / 10.2 / 10.8 / 11.6 / 10.8 (o2b-pb's rule: 10.8 / 11.0 / 11.6 / 11.8 / 11.9 / 12.5). mIoU at 0 s is 28.8 / 30.6 / 31.7 / 31.1 / 31.8 / 32.2, and the trunk holds (mIoU 25.8 at 0 s). The learned claim swings by up to 1 VPQ between epochs, while o2b's rose steadily. Full val runs both queues from 02:47, at 2.9 s per sample.
         - **Full val (7 Nov): the learned rules fail the gate, and the assignment training improves the masks for the hand rules.**

           | o3's epoch 6 | VPQ / OccSTQ on all val (6,019) | PanoBench's set (5,119): VPQ / OccSTQ (AQ, SQ) | At 0 s: found / bloated / unclaimed | False positives on / off objects |
           |---|---|---|---|---|
           | Learned | 10.9 / 20.8 | 10.7 / 20.1 (13.8, 29.5) | 31.5% / 2.3% / 8.9% | 27.1 / 28.3 |
           | Learned, tokens together (`learned_sum`) | 10.9 / 21.6 | 10.7 / 20.9 (14.8, 29.6) | 32.1% / 3.9% / 5.3% | 29.1 / 41.7 |
           | Any, by score (o2b as trained) | 10.5 / 21.3 | not saved | 27.8% / 11.0% / 4.0% | 16.3 / 49.4 |
           | Thing, by mask | **11.8** / 21.2 | not saved | 31.3% / 4.8% / 3.7% | 21.1 / 32.6 |

           On all val the others score: r1 11.0, step 0 11.0, the best model (all the data) 11.4, o2b with thing claims by mask 11.3, and with its mask threshold at 0.3 11.2 / 21.3. On PanoBench's set they score 0.1-0.2 VPQ and 0.7 OccSTQ lower than on all val (r1 10.9 / 20.9; o2b at 0.3 11.1 / 20.6).
           - **The learned rules fail:** 10.7 / 20.1 and 10.7 / 20.9, against r1's 10.9 / 20.9. `learned_sum` ties r1's OccSTQ, the best of design 3 so far (o2b's best 20.6), through association: OccAQ 14.8, against o2b's 14.4 as trained and r1's 15.0. In Boston its OccAQ is 17.4 (o2b at 0.3 17.0, r1 17.9), and on the held-out val (after the first 1000 samples) it leads r1 on OccSTQ, 21.4 against 21.3, at VPQ 10.8 against 11.0.
           - **The assignment training improves the masks:** with o2b's thing claims by mask, o3's weights score VPQ 11.8 on all val, against 11.3 from o2b's own weights, the best of any model so far. Its OccSTQ on all val, 21.2, is below `learned_sum`'s 21.6.
           - **So the trade-off holds:** the rule with the best VPQ is not the one with the best OccSTQ.
           - **Next (`work_dirs/queues/pb_o3_rules.sh`):** three more rules on o3's epoch 6, saved and scored on PanoBench's set: thing claims by mask, the same at a mask threshold of 0.3, and `learned_sum` on the voxels the refiner labels as things (`things=True`, new). With `things=True` the refiner's semantics decide which voxels can take an ID, and the learned assignment decides which token gets them. Val is split over GPUs 1 and 2 (`infer_sweep.py a:b` and `--save-all`, new).
           - **The first try lost its second half:** in online mode the loader skips a sample's earlier frames and the trunk reads them from its cache of image features, so a range that starts mid-scene crashes. A range now first runs the earlier samples of its scene, unscored and unsaved. Checked on samples 50-55 against the run from sample 0: the same IDs and voxels up to GPU float noise (one voxel in 400,000, and the scores' last digits). The second half reran on both GPUs (`pb_o3_rules_b.sh`).
           - **On the first half (samples 0-3009, all scored), VPQ / OccSTQ:** thing claims by mask 12.5 / 21.5, at a mask threshold of 0.3 12.2 / 21.7, and `learned_sum` on thing voxels 11.5 / 21.3. Keeping the learned rule to thing voxels loses to the hand rule on both metrics.
           - **Complete (7 Nov, 14:00): design 3 fails the gate under every rule.** VPQ, OccSTQ and the forecast mIoU on PanoBench's set (5,119 samples); RayPQ at 0 s on all 6,019:

             | o3's epoch 6, and the references | VPQ | OccSTQ (AQ, SQ) | RayPQ@2m at 0 s (things) | Forecast mIoU, 1-3 s |
             |---|---|---|---|---|
             | r1 (the gate) | 10.9 | 20.9 (15.0, 29.0) | 16.5 (12.1) | 27.71 |
             | The best model (all the data) | 11.3 | 21.2 | 17.0 | 28.23 |
             | Learned | 10.7 | 20.1 (13.8, 29.5) | 14.2 (8.4) | 28.19 |
             | Learned, tokens together (`learned_sum`) | 10.7 | 20.9 (14.8, 29.6) | 14.6 (9.1) | 28.26 |
             | `learned_sum` on thing voxels | 10.7 | 20.5 (14.3, 29.3) | 14.4 (8.8) | 28.04 |
             | Thing, by mask | **11.6** | 20.6 (14.4, 29.3) | 16.5 (12.2) | 28.05 |
             | Thing, by mask at 0.3 | 11.4 | 20.8 (14.7, 29.3) | not scored | not scored |

             The sixth rule, o2b's as trained (any claims by score), scores VPQ 10.5 already on all val and was not saved.
             - **The hand rule's VPQ lead holds in every location.** It is the best VPQ of any model, above the best model on all the data (11.3). Against r1 it gains on the large classes (car 30.8 against 29.0, truck 23.1 against 21.4, bus 26.1 against 24.7) and on barriers (8.2 against 6.9). It leads r1 on VPQ in all five slices: held-out val 11.6 against 11.0, Boston 12.7 against 12.1, one-north 11.2 against 10.1, Queenstown 6.9 against 6.0, Holland Village 5.5 against 4.7.
             - **Its OccSTQ falls short through association:** OccSQ is above r1's in every slice (29.3 against 29.0 overall), but OccAQ is 14.4 against 15.0. The loss lies in Boston (16.9 against 17.9) and on the held-out val (15.1 against 15.8); in the Singapore slices OccAQ is within 0.2 of r1's. A mask threshold of 0.3 recovers 0.3 OccAQ and costs 0.2 VPQ.
             - **The learned rules lose VPQ on the large classes too:** `learned_sum` scores car 28.9 and truck 20.8 (the hand rule on the same weights 30.8 and 23.1), RQ 16.1 against 17.5. Its things' RayPQ@2m at 0 s falls to 9.1 against 12.2, with more false positives off objects (41.7 against 32.6, table above).
             - **Keeping the learned rule to thing voxels does not help:** 10.7 / 20.5, the same VPQ as `learned_sum` and less OccSTQ.
             - **No design earns the all-data run:** step 0 ties r1 (10.8 / 20.9), designs 1 and 2 failed on our labels, and design 3 fails under every rule tried. Every rule here was compared on val, the benchmark's evaluation set, so picking the best of them is itself selection on that set.
             - **Decision open (7 Nov):** close the end-to-end track and report design 3 as above; or o3 with thing claims by mask on all the data (about 36 h, outside the gate's rule; with r1's gain from all the data, +0.4 / +0.3, about 12.0 / 20.9 against the best model's 11.3 / 21.2); or one more 25% variant aimed at association.
5. **RayPQ at 0 s** (PanoBench's `evaluator/ray.py` and `panoptic.py`), for the official panoptic comparison.
   - Ported 3 Nov: `tools/panoptic/eval_raypq.py`, RayIoU and RayPQ at 1 / 2 / 4 m.
     - Rays leave each camera through every 4th pixel of the 256 × 704 input (67,584 per frame) and stop at the first occupied voxel; both grids are free outside the valid mask.
     - Its renderer is our `lib/dvr`, byte-identical to PanoBench's.
     - `--future-frames 0 2 4 6` also scores the forecast frames from their own keyframes' cameras (our extension).
   - **Checked:**
     - Against PanoBench's own functions on 12 val frames: identical rays, hits, confusion matrices, RayIoU and RayPQ. This needs their float32 arithmetic for the ray inputs; in float64, 1-2% of rays hit the next voxel of the same surface.
     - The ground truth against itself gives 100.
     - The projections equal our test pipeline's `lidar2img @ ego2lidar` (5e-6).
     - 6 unit tests (`tools/panoptic/test_eval_raypq.py`).
   - Queued (`work_dirs/queues/pb_raypq.sh`, GPU 2): the zero-shot head, then the retrained head.
   - The zero-shot run first failed: the JIT loader asks CUDA for the cards' architectures, which starts CUDA in the parent, and a forked worker cannot use it. The workers are now spawned and load `lib/dvr` themselves; on 60 samples, 2 workers and one process give identical output. Rerun 3 Nov 15:30 (`work_dirs/queues/pb_raypq0.sh`).
   - **Zero-shot result (all 6,019 val samples at 0 s; `s2-mln-pbtrunk/raypq.log`):**
     - RayPQ 4.5 / 7.7 / 10.2 at 1 / 2 / 4 m, nearly all from stuff: RayPQ_st 11.7 / 20.0 / 26.6, things 0.2-0.4.
     - That is Panoptic-FlashOcc's level without a working object head.
     - RayIoU 29.7 / 37.3 / 42.1, which is the trunk's.
   - **Step 2's retrained head (all 6,019 val samples at 0 s; `s2-mln-pb/raypq.log`; 7 min with 3 workers on GPU 1):**
     - RayPQ 8.0 / 13.9 / 18.7 at 1 / 2 / 4 m: things 5.8 / 10.2 / 13.9, stuff 11.7 / 20.0 / 26.6 (the trunk's, as zero-shot).
     - Between the paper's two panoptic baselines, which predict only the current frame: Panoptic-FlashOcc 3.2 / 7.0 / 10.8 and SparseOcc 11.2 / 16.5 / 20.1.
     - RayIoU 30.7 / 38.6 / 43.5: the head's object classes add 1.0-1.4 to the trunk's.
     - Per class at 2 m: car 32.2, bus 23.5, truck 20.5; pedestrian 0.5, cone 1.5, bicycle 2.4.
     - **Over the forecast (our extension; 5,119 samples, each frame from its own keyframe's cameras; `raypq_horizons.log`):** RayPQ@2m 13.9 / 11.1 / 9.2 / 7.5 at 0 / 1 / 2 / 3 s (things 10.2 / 6.9 / 5.4 / 4.2, stuff 20.0 / 18.0 / 15.5 / 13.1), RayIoU@2m 38.4 / 33.4 / 29.5 / 25.9.
   - **r1's refiner over the forecast (`r1-pb/raypq_horizons.log`, `work_dirs/queues/pb_raypq_r1h.sh`, GPU 1 beside the best model's training, which kept its speed):** RayPQ@2m 16.5 / 13.6 / 11.7 / 10.1 (things 12.1 / 8.6 / 6.8 / 5.6, stuff 23.8 / 22.0 / 19.7 / 17.5), RayIoU@2m 40.0 / 35.0 / 31.0 / 27.5. It leads step 2 by 2.5-2.6 RayPQ at every horizon.

## 0b. Second round of end-to-end designs (10 Nov)

Decided 10 Nov: continue with end-to-end designs. The plan is in `/home/alkhashe/.claude/plans/reactive-bubbling-biscuit.md`; this section records its measurements and results.

**Why boxes (measured 10 Nov, val at 0 s, valid voxels; o3's saved output with thing claims by mask, o1b-pb's boxes at score 0.3).** PanoBench places a prototype mesh in each annotated box (paper, section III-D), so an object's voxels are almost a function of its box. A hit is an IoU above 0.5 with the true object, as VPQ counts it.

| On 201 val samples (3,391 objects) | Objects found |
|---|---|
| o3's tokens claiming forecast voxels | 33.1% |
| Painting the detector's boxes as they are | 28.6% |
| Either | 40.0% |
| Painting the true boxes with centre noise of 0.6 / 0.4 / 0.2 m per axis | 41.9% / 58.1% / 80.2% |
| Painting the true boxes (402 samples) | 94.2% |

- **Per class, claims / paint / either:** cars 60.0 / 52.0 / 68.3, trucks 46.8 / 25.4 / 51.2, buses 50.9 / 40.0 / 58.2, barriers 15.5 / 13.8 / 23.6, pedestrians 2.1 / 4.8 / 6.6, cones 1.0 / 7.1 / 8.0.
- **Box precision is what is missing:** the detector's cars are within 0.5 m for 36% of the true cars (AP 16.0 / 42.8 / 69.7 / 82.6 at 0.5 / 1 / 2 / 4 m). Pedestrians need about 0.2 m (59.7% found at 0.2 m of noise, 24.3% at 0.4 m).
- **The forecast places vehicles better than the tokens:** shifting each detected box to hold the most forecast object voxels cuts the cars' median centre error from 0.50 to 0.36 m (trucks 0.69 to 0.53, bicycles 0.66 to 0.46). It hurts barriers (0.78 to 1.10) and cones, which stand in rows.
- **Recall is not the main gap:** the forecast covers at least half of 10.8% of the objects that the detector misses within 2 m (trucks 30.6%, trailers 34.0%), but o3's tokens already claim 64% of those.
- **Cross-check:** this separate count of found objects gives 32.2% on 402 samples, against the evaluator's 31.3% on all val.

**The designs (all on o3's tokens, from o1b-pb; boxes stay training targets, and denoising with true boxes is left out):**
- **Design 4, shape tokens:** each token decodes its object's complete shape in its box frame and may take voxels the refiner calls free; a quality head scores the mask.
- **Design 5, forecast-following tokens:** refinement layers in which a token reads the refiner's features around its box in every frame and corrects that frame's box.
- **Design 6, object canvas:** the tokens' boxes drawn into a BEV canvas that a second refiner stage reads. Tested first with the frozen detector's boxes.
- **Gate, unchanged:** 25%, 6 epochs, VPQ > 10.9 and OccSTQ > 20.9 on PanoBench's set. Decode options are chosen on every 5th val scene, and the verdict must also hold on the other scenes.

**Step 0, the tests the designs rely on (10 Nov).** The suite passes as it was (114 model tests, 71 tool tests). Added:
- `tests/test_object_token_head.py`: the tokens' image sampling without stubs up to the sampling operator (a box centre projected into the seeing camera of each frame, moved back along its velocity), and the feature grouping by content. The old grouping test checked only a shape.
- `tools/panoptic/test_eval_panoptic.py`: `infer_sweep.py`'s range logic, now three functions in `eval_panoptic.py` (`sample_range`, `scene_start`, `in_protocol`): two halves score PanoBench's set exactly once.
- `tests/test_panobench_labels.py`: the training and the evaluation reader decode a label file alike.
- `tools/panoptic/test_panoptic_metrics.py`: OccSQ against a hand-computed 4/9 and against `eval_panobench.py`'s mIoU. They differ only for a class predicted but absent from the ground truth, which OccSQ scores 0.
- `tools/panoptic/test_eval_boxes.py`: mATE and the forecast centre error (scoring moved into `score`).
- `tools/panoptic/test_gen_object_targets.py`: on the real labels, the boxes hold their objects' voxels and reproduce them when painted.
- `tools/panoptic/test_baselines.py`: `baselines.py b3 --pred-boxes --paint own|only|new` (new).
- `tools/panoptic/smoke_e2e.py` (new, GPU): the config's trunk forecast equals a saved one, a few training steps (finite losses, gradient routing, peak memory), and a finished checkpoint reproduces its saved predictions through today's code.
- **Dev split:** `tools/panoptic/analysis/val_dev.py` wrote `data/panobench/splits/infos_val_dev.pkl` (every 5th val scene: 30 scenes, 1,206 samples, all four locations) and `infos_val_rest.pkl` (120 scenes, 4,813 samples).

**Paint check (10 Nov; `work_dirs/queues/pb_paint_check.sh`, `pb_paint_check2.sh`; CPU).** The detector's boxes (o1b-pb, `boxes_val.pkl`) painted into o3's saved output (thing claims by mask, `o3-pb/rules/preds`), PanoBench's set. A painted box takes every voxel inside it grown by 0.4 m. "Beside" paints every box, joined to a claimed object it overlaps; "new only" paints only the boxes whose object the claims do not hold. The first run of "beside" let a box change ID between frames (1,255 switches); the rerun keeps one ID per box.

| Output (box score) | VPQ | OccSTQ (AQ, SQ) | ID switches | Car / truck / bus | Pedestrian / cone / barrier |
|---|---|---|---|---|---|
| o3's claims | 11.6 | 20.6 (14.4, 29.3) | 100 | 30.8 / 23.1 / 26.1 | 0.7 / 0.6 / 8.2 |
| Paint alone, no claims (0.3) | 9.7 | 20.6 (14.2, 29.7) | 111 | 25.2 / 15.9 / 21.1 | 3.1 / 4.4 / 9.2 |
| Beside (0.3) | 10.1 | 22.5 (17.0, 29.7) | 265 | 25.4 / 18.7 / 21.7 | 2.3 / 2.2 / 6.9 |
| Beside (0.5) | 10.6 | 22.0 (16.1, 29.9) | 221 | 27.0 / 20.0 / 22.6 | 2.2 / 1.9 / 7.7 |
| New only (0.3) | 10.8 | 21.8 (16.0, 29.7) | 251 | 28.1 / 20.6 / 24.6 | 2.2 / 2.0 / 6.7 |
| New only (0.5) | 11.4 | 21.4 (15.3, 29.9) | 204 | 29.8 / 22.0 / 25.5 | 2.1 / 1.8 / 7.5 |

- **Painting buys OccSTQ, claims buy VPQ:** every paint rule lifts OccSTQ above r1's 20.9 (by association, AQ 14.4 to 15.3-17.0) and the small classes' VPQ, and every one lowers the vehicles' VPQ. The fewer boxes are painted, the closer VPQ stays to the claims'.
- **Not a result:** the rules use a second model's boxes and were compared on the scored set. They show what design 4 has to learn: when a token should paint. The check's go criterion (not both metrics fall) is met.
- **Dev and rest scenes separately** (`work_dirs/queues/pb_paint_split.sh`, `o3-pb/rules/split/`), VPQ / OccSTQ:

  | Output (box score) | Dev scenes (1,206 samples) | Other scenes |
  |---|---|---|
  | o3's claims | 10.2 / 20.0 | 12.0 / 20.7 |
  | Beside (0.3) | 8.0 / 21.6 | 10.6 / 22.7 |
  | Beside (0.5) | 8.4 / 21.1 | 11.3 / 22.1 |
  | New only (0.3) | 9.4 / 21.1 | 11.2 / 22.0 |
  | New only (0.5) | 10.0 / 20.8 | 11.8 / 21.5 |

  The order of the rules is the same on both parts, so the dev scenes rank decode options as the rest does. The dev scenes are harder (o3: 10.2 against 12.0 VPQ), so gate values are compared on the rest or on the whole set, never on dev alone.

**A paint rule on o3 alone clears the gate's two values (10 Nov; one model, a decode rule; `work_dirs/queues/pb_paint_check2.sh` part B, `pb_paint_small.sh`, `pb_paint_small2.sh`).** The boxes are o3's own tokens' (`o3-pb/boxes_val.pkl`, `eval_boxes.py --save` on all val: mAP 28.3, mATE 0.84 m), so a painted box carries the ID its token gave its claimed voxels.

| o3's output, PanoBench's set | VPQ | OccSTQ (AQ, SQ) | ID switches |
|---|---|---|---|
| Claims | 11.64 | 20.55 (14.40, 29.35) | 100 |
| Every box completes its object, score 0.3 | 10.77 | 22.44 (17.02, 29.57) | 163 |
| Every box completes its object, score 0.5 | 10.89 | 22.06 (16.35, 29.77) | 137 |
| Only objects without a claimed voxel, score 0.3 | 11.53 | 20.92 (14.88, 29.40) | 134 |
| Only objects without a claimed voxel, score 0.5 | 11.69 | 20.81 (14.71, 29.45) | 112 |

- **Per class:** completing lifts the small classes (pedestrian 0.7 to 2.4, cone 0.6 to 2.5, motorcycle 2.7 to 3.7) and lowers the vehicles (car 30.8 to 27.6, bus 26.1 to 23.4, truck 23.1 to 20.2, construction vehicle 10.7 to 7.3): a box 0.5 m off spoils a mask that was already above IoU 0.5.
- **The size-limited rule:** a box adds an object that has no claimed voxel in the frame, and a box below 4 m³ (pedestrians, cones, barriers, bicycles, motorcycles; a car is about 15 m³) also completes its object (`baselines.py b3 --paint new --paint-complete 4`).
- **Chosen on the dev scenes, checked on the others** (VPQ / OccSTQ):

  | | r1 (the gate) | o3's claims | Size-limited, 0.2 | Size-limited, 0.3 | Size-limited, 0.5 |
  |---|---|---|---|---|---|
  | Dev scenes | 9.56 / 19.88 | 10.16 / 20.01 | 9.62 / 21.44 | 10.49 / 21.18 | **10.65 / 20.96** |
  | Other scenes | 11.25 / 21.10 | 12.03 / 20.66 | | | **12.40 / 21.71** |
  | PanoBench's set | 10.91 / 20.89 | 11.64 / 20.55 | | | **12.02 / 21.59** |

  The score of 0.5 was chosen on dev (the larger of its two margins over r1); only that rule was then run on the other scenes and the whole set. It beats r1 and the claims on both metrics in all three rows. Per class on the whole set: pedestrian 2.4, cone 2.5, motorcycle 3.7, barrier 8.7, car 30.5, truck 22.8, bus 25.8. OccAQ per horizon 26.7 / 21.0 / 17.3 / 14.4 against r1's 23.9 / 19.7 / 17.0 / 14.8: the gain is largest at 0 s and gone at 3 s.
- **What is not clean:** the idea of limiting by size came from the per-class results on the whole scored set; only the score was chosen on dev. And val is still the set every choice of this project was made on.
- **In the head too:** `ObjectTokenHead` `test_cfg box_paint=dict(score=0.5, complete_below=4.0, grow=0.2)` applies the rule after the claims (`_box_paint`), so any token model can decode with it. A test compares it with the tool's `paint_boxes` on saved claims and boxes, voxel for voxel in every frame, beside hand-stated expectations.
- **Saved output:** `baselines.py --save-dir` (new) writes a baseline's output as prediction files (`o3-pb/rules/preds_small05`, the 5,119 samples of PanoBench's set; scored again from the files: 12.0 / 21.6).
- **PanoBench's forecast metric on it (mean over 1-3 s):** mIoU 28.65 / IoU 64.98, against the claims' 28.05 / 65.13 and r1's 27.71 / 64.81. The painted voxels raise the class score by 0.6 and cost 0.15 of occupancy IoU. RayPQ waits for a free GPU.

**Design 4, implemented (10 Nov; `models/panoptic/object_token_head.py`, `configs/panobench/o4_shape_tokens_pb.py`).** Off by default, so o1b, o2b and o3 run as before.
- **Shape term (`shape=True`):** the mask logit gains a product of a token code (`shape_tok`, zero at the start) and a code of the voxel's position in the token's box frame (`shape_pos`, sine encoding), zero beyond 1.5 times the box.
- **Candidates (`_pool`):** training voxels are the refined occupied ones, the labelled object voxels and 512 voxels drawn in each matched token's grown box, so a mask learns to say no to free space inside its box.
- **Quality head (`quality_weight=1`):** trained on exp(-centre error) of the matched tokens; the test score is class score × quality.
- **Painting at test time (`test_cfg.paint`):** the unlisted voxels of a kept token's box grown by 0.4 m become candidates (free); a token with quality ≥ `paint_thr` may claim them, and they take its class. Unclaimed candidates are dropped.
- **Tests (`tests/test_object_token_head.py`, 16 pass):** the shape term's zero start, box frame and reach; the candidates of a yawed box against brute force; on a toy scene the head did not train on, tokens complete the half of each object the refiner misses and leave the hollow core and the road; a token unsure of its box does not paint; the painted output survives saving and loading; the quality target and score.
- **Run (`work_dirs/queues/pb_o4.sh`):** GPU 2, and GPU 1 only when no process runs on it (decided 10 Nov; GPU 0 never). With GPU 1 in use: one process, one sample per step, gradients accumulated over 2 steps (`GradientCumulativeFp16OptimizerHook`), warm-up 1000 steps, about 18 h; the watch scores an epoch only if GPU 1 is free at that moment (`train_watch.sh`, `WATCH_IDLE`).
- **Smoke test before the run (`work_dirs/panobench/smoke/`):** o3's checkpoint reproduces its saved classes and IDs through today's code (0.000% of a frame's voxels differ); o4's config keeps the trunk's forecast (0.000%); 8 training steps give finite losses, a gradient in every trainable group of the head and none in the frozen parts, peak memory 13.7 GB (15.5 GB reserved).
- **Started 10 Nov 14:29 on GPU 2 alone** (GPU 1 was in use): `work_dirs/panobench/o4-pb`, 7,033 steps per epoch at 1.4 s, about 17 h.

**Design 5, implemented (10 Nov; `ObjectTokenHead` `follow_reach`, `configs/panobench/o5_forecast_following_pb.py`).** Off by default; not trained yet.
- **Following layers:** after the image layers, one layer per entry of `follow_reach=(1.5, 0.75)` corrects every token's box in every frame. It reads the refiner's BEV features and the columns' thing and occupancy probabilities on an 8 × 8 lattice over the box grown by that reach, in the frame's own ego frame, and gives a shift along the box's length, width and height, a turn, and an update of the token's feature in that frame. Each layer starts from the boxes of the one before.
- **Changed from the plan:** the plan had a 6 × 6 lattice over the box grown 1.5 times. The tokens' errors are metres whatever the box's size (0.8 m at 0 s, 2.0 m at 3 s), and 1.5 times a pedestrian's box reaches 0.5 m, so the lattice grows by metres, 1.5 m and then 0.75 m. On the toy scenes below, 8 × 8 ends at 0.07 m and 6 × 6 at 0.08 m.
- **Zero start:** the shift and the feature update start at zero, so a head loaded without the layers decodes exactly as before.
- **Losses:** L1 of the centre and heading of each layer's matched boxes against the true boxes in every frame the object is in (`loss_obj_follow`, weight 0.5). The masks, the painting, the quality target and the saved boxes use the corrected boxes; the decoder's own boxes are saved beside them (`raw_*`).
- **Stop rule's tool:** `eval_boxes.py` scores the corrected boxes and the decoder's on the same samples and prints the cut in mATE.
- **Tests (`tests/test_object_token_head.py`, 24 pass; `tools/panoptic/test_eval_boxes.py`):**
  - The lattice reads maps at hand-computed points of a yawed box, and zeros outside the grid.
  - Each frame's lattice reads that frame's forecast in that frame's ego frame, under ego motion.
  - A correction moves a box along its own axes, and the second layer starts from the first layer's boxes.
  - One token's correction does not depend on another token's box.
  - A shape head's weights loaded into a head with the layers give the same voxels, classes, IDs, boxes and scores.
  - The follow loss equals a hand-computed value and skips frames without the object; the quality target follows the corrected boxes.
  - Trained on random toy scenes, a new one every step, boxes 0.6 m off on average end within 0.2 m on 30 scenes drawn afterwards, for cars and pedestrians (measured: 0.60 m to 0.07 m).
- **Mutation check:** ten plausible bugs put in one at a time (x and y swapped in the sampling, boxes not moved into the frame, every frame reading the 0 s forecast, a sign error in the shift, the lattice without its reach, length and width swapped, absent frames in the loss, a non-zero start, the quality reading the frame embedding, layers not chained). Nine failed a test at once; the tenth (layers not chained) passed, so a test for it was added, which it now fails.
- **Logged in training:** the matched tokens' centre error at 0 s before and after the layers (`obj_err0_decoder`, `obj_err0_followed`), a training-set view of the stop rule while no GPU is free for `eval_boxes.py`.

**Queued on GPU 2 (10 Nov; both rules were fixed before any o4 output existed).**
- **Design 4's evaluation (`work_dirs/queues/pb_o4_eval.sh`), after its training:**
  - A guard first: o3's checkpoint must reproduce its saved classes and IDs on the first dev samples through today's code (`smoke_e2e.py --infos`).
  - Eight decodings of epoch 6 on the dev scenes, on the same forward passes (`infer_sweep.py --infos --no-score --save-all`, both new): trained; claims only; learned painting at quality 0.3 and 0.7; a score of 0.3; the hand rule on the claims at 0.5 and 0.3; the hand rule beside the learned painting.
  - **Choice:** the decoding with the largest smaller margin over r1 on dev, min(VPQ − 9.56, OccSTQ − 19.88). For reference: o3's claims 0.13, o3 with the hand rule 1.08.
  - Then the other scenes with the chosen decoding, the trained one and the claims alone; scores on the other scenes and on PanoBench's set; PanoBench's forecast metric and RayPQ.
- **Design 5's training (`work_dirs/queues/pb_o5_v2.sh`), after that:**
  - **Base:** on design 4 (`o5_forecast_following_pb.py`) if design 4's best dev margin exceeds 1.08, o3's with the hand rule; otherwise on design 3 with the hand rule (`o5b_following_on_o3_pb.py`).
  - The smoke test of that config, then the training as `pb_o4.sh` ran it, on GPU 2 alone (`work_dirs/queues/o5_run.sh`).
  - **Stop rule, by hand:** after epoch 2, the logged centre error after the layers must be at least 15% below the decoder's.
  - `pb_o5_v2.sh` replaced `pb_o5.sh` on 10 Nov 19:45, while that one was still waiting and no o4 output existed. The rule for the base is unchanged. What changed: the run no longer takes GPU 1, which has its own queue now, and a variant is trained only once (a lock).
  - **Evaluation, fixed on 11 Nov before either variant trained a step (`work_dirs/queues/pb_o5_eval.sh <o5|o5b>`; not started yet, to be launched once a variant trains):** as design 4's. Decodings on the dev scenes, the one with the largest smaller margin over r1 chosen there, then the other scenes with the chosen one, the trained one and the claims alone.
    - On design 4 (o5): design 4's eight decodings.
    - On design 3 (o5b), six: the trained one (the hand rule at a score of 0.5, boxes below 4 m³ complete their objects); the claims alone; the hand rule at a score of 0.3 and of 0.7; the hand rule completing boxes below 30 m³ (through cars) and all boxes. With o3's boxes, completing the vehicles from their boxes lost; the last two ask whether the corrected boxes make it pay, which is what design 5 is for.

**GPU 1's own queue (10 Nov 19:45; the user's instruction to check the GPU routinely and take it when it frees).**
- **The watcher (`work_dirs/queues/gpu1_watch.sh`, detached):** every 5 minutes it looks at GPU 1. If no process runs there and no memory is held, and that is still so 2 minutes later, it runs the next job of `work_dirs/queues/gpu1/` there, one at a time. A failed query counts as in use. It never uses GPU 0 and never touches another user's process; it only logs when GPU 0 empties. Log: `work_dirs/queues/gpu1/watch.log`; `touch work_dirs/queues/gpu1/stop` ends it.
- **Tested** against a stand-in `nvidia-smi` and dummy jobs (13 checks): nothing runs while a process or memory is on the GPU, on a failed query, or when the GPU is free for less than the confirmation time; jobs run in order; a job that is not ready is tried again; ended and failed jobs do not run again; a job added later is picked up.
- **Jobs, in order:**
  1. `10_raypq_small05.sh`: RayPQ of design 3 with the size-limited paint rule, the one metric of that result still missing.
  2. `20_o5b.sh`: design 5 on design 3 with the hand rule (o5b), 25%, 6 epochs, on GPU 1 alone. It needs nothing of design 4, so it does not wait for it. If design 4 then wins on dev, GPU 2 trains o5 on design 4 beside it; if not, GPU 2's queue finds o5b held and stays free.
- The rule above still decides which variant counts as design 5 for the gate; the other one is reported as an extra.

**Morning of 11 Nov.** Design 4's training ended at 07:02 (6 epochs, no epoch scored: GPU 1 never freed). Its evaluation started at 07:04; the guard passed (o3's checkpoint reproduces its saved classes and IDs on the dev samples, 0.000% differ). The eight dev decodings run at about 9 s per sample, limited by one CPU core, so the dev scores come at about 10:30 and the rest at about 16:00, later than the 5 hours estimated.

**Design 4 on the dev scenes (11 Nov 11:47; `work_dirs/panobench/o4-pb/dev/choice.log`). It does not beat design 3 with the hand paint rule, so design 5 builds on design 3 (o5b).**

| Dev scenes (1,206 samples), epoch 6 | VPQ | OccSTQ | OccAQ | Smaller margin over r1 |
|---|---|---|---|---|
| r1 | 9.56 | 19.88 | | 0 |
| o3's claims | 10.16 | 20.01 | | +0.13 |
| o3 with the hand rule | 10.65 | 20.96 | | **+1.08** |
| 0. o4 as trained (claims, learned painting at quality 0.5) | 9.90 | 20.22 | 14.71 | +0.34 |
| 1. o4's claims alone | 10.60 | 19.27 | 13.63 | −0.61 |
| 2. learned painting at quality 0.3 | 9.25 | 20.61 | 15.36 | −0.31 |
| 3. learned painting at quality 0.7 | 10.56 | 19.55 | 13.95 | −0.33 |
| 4. a score of 0.3 | 8.73 | 19.18 | 13.26 | −0.83 |
| 5. claims with the hand rule at 0.5 | 10.79 | 19.72 | 14.07 | −0.16 |
| 6. learned painting with the hand rule at 0.5 (**chosen**) | 9.97 | 20.38 | 14.89 | +0.41 |
| 7. claims with the hand rule at 0.3 | 11.12 | 20.26 | 14.63 | +0.38 |

- **By the rule fixed before:** design 4's best margin is 0.41, below 1.08. Design 5's base is design 3 with the hand rule.
- **The learned painting trades VPQ for OccSTQ, and no threshold gets both.** From quality 0.7 to 0.3 the VPQ falls from 10.56 to 9.25 while OccSTQ rises from 19.55 to 20.61. It costs the large vehicles: bus 22.1 to 17.6 and truck 24.2 to 22.1 between the claims alone and the trained decoding, with pedestrians (0.7 to 1.1) and cones barely gaining.
- **The shape term helps the claims' VPQ and hurts their tracking:** o4's claims alone reach 10.60 against o3's 10.16, but OccSTQ 19.27 against 20.01.
- **The hand rule still adds on design 4's claims** (decoding 7: 11.12, the highest dev VPQ of any model), but its OccSTQ stays 0.7 below o3 with the rule.
- Decodings 6 and 7 are 0.03 apart in the margin, so the choice between them is within noise; both are far below 1.08, so the verdict on the base does not depend on it.
**Design 4 on the other scenes and PanoBench's set (11 Nov 17:56; `work_dirs/panobench/o4-pb/metrics_k*.json`, `metrics_rest_k*.json`). It misses the gate on OccSTQ and stays below design 3 with the hand rule in every row.**

| VPQ / OccSTQ | r1 (the gate) | o3's claims | o3 with the hand rule | o4, chosen on dev (6) | o4 as trained (0) | o4's claims alone (1) |
|---|---|---|---|---|---|---|
| Dev scenes | 9.56 / 19.88 | 10.16 / 20.01 | **10.65 / 20.96** | 9.97 / 20.38 | 9.90 / 20.22 | 10.60 / 19.27 |
| Other scenes | 11.25 / 21.10 | 12.03 / 20.66 | **12.40 / 21.71** | 11.98 / 20.75 | 11.89 / 20.57 | 11.85 / 19.31 |
| PanoBench's set | 10.91 / 20.89 | 11.64 / 20.55 | **12.02 / 21.59** | 11.56 / 20.71 | 11.47 / 20.53 | 11.60 / 19.33 |

- **Gate (VPQ above 10.9 and OccSTQ above 20.9 on PanoBench's set):** VPQ 11.56 passes, OccSTQ 20.71 does not. On the other scenes it is also below r1's OccSTQ (20.75 against 21.10). No file is missing (`eval_errors.log` is empty); ID switches 50 / 52 / 37 for the three decodings.
- **Against design 3:** with its own best decoding, design 4 is level with o3's claims alone (VPQ −0.08, OccSTQ +0.16) and below o3 with the hand rule by 0.46 VPQ and 0.88 OccSTQ. The shape term, the quality head and the learned painting together bought nothing that the hand rule does not do better.
- **Per class on PanoBench's set (chosen decoding; o3 with the hand rule in brackets):** car 32.2 (30.5), bus 24.9 (25.8), truck 22.9 (22.8), barrier 8.9 (8.7), pedestrian 1.5 (2.4), traffic cone 1.5 (2.5), motorcycle 2.5 (3.7). Cars gain, the small classes lose.
- **The hand rule adds little on top of the learned painting** (11.47 / 20.53 to 11.56 / 20.71; on o3 it added 0.38 / 1.04). A reading from the definitions, not measured: design 4's score is class × quality, so a token above the rule's score of 0.5 has a quality above 0.5 and already paints by itself; the rule finds few boxes left. The learned painting claims the voxels its mask picks inside the box, the rule paints the whole box, and for a pedestrian or a cone the whole box is what the metric needs.
- **PanoBench's forecast metric (mean over 1 to 3 s):** mIoU 28.73 / IoU 64.72 for the chosen decoding and 28.61 / 64.73 as trained, against 28.65 / 64.98 for o3 with the rule, 28.05 / 65.13 for o3's claims and 27.71 / 64.81 for r1.
- **RayPQ at 0 s, 1 / 2 / 4 m:** 11.70 / 16.84 / 20.24 (chosen) and 11.73 / 16.87 / 20.27 (as trained), against 12.50 / 17.76 / 21.25 for o3 with the rule, 11.84 / 16.54 / 19.80 for o3's claims and 11.60 / 16.46 / 20.09 for r1. Pedestrian at 2 m: 4.0 against the rule's 9.7 on o3; traffic cone 4.5 against 6.7.
- **Not controlled:** o3-pb trained on two GPUs with one sample each, o4 on one GPU with gradients accumulated over 2 steps. The control run below (o3c) trains design 3 with o4's recipe; until it is in, differences of a few tenths between designs 3 and 4 are not results.

**Queue changes on 11 Nov 12:00, after the dev scores.**
- **Design 4's other scenes in two halves (`pb_o4_eval_b.sh` replaced `pb_o4_eval.sh` 5 minutes into that inference):** beside the canvas training a sample took 7.3 s, which put the end at about 21:40. The decodings are the ones chosen above; nothing else changed. Measured over the first 10 minutes: 4.2 s per sample for the two halves together (8.5 s each), so the inference ends at about 17:35. The canvas training's step went from 0.67 to 0.75 s, which moves its end from 16:10 to about 16:45; its dev evaluation needs 9 GB free and so starts when a half has ended.
- **Design 5 also waits for the canvas test's evaluation (`pb_o5_v3.sh` replaced `pb_o5_v2.sh`, still waiting):** a training leaves GPU 2 no room for an inference, while inferences run side by side. Without the wait the training could have started between two parts of that evaluation and blocked it for 17 hours. The base rule is unchanged and now gives o5b.

**Correction on the GPUs (11 Nov 12:25).** The 18.4 GB on GPU 0 and the 5.2 GB on GPU 2, called other users' jobs in these notes since 29 Oct, are not. They are held by 16 leftover data-loader workers of this project's own `val.py` runs of 27 to 29 Oct (r1, v1, s2-refiner on GPU 0; r2 on GPU 2): parent gone, asleep, about 39 GB of RAM. `nvidia-smi` lists the dead main processes (no `/proc` entry, name "[Not Found]"), and the workers' `CUDA_VISIBLE_DEVICES` match. Only the training on GPU 1 is another user's. The user then said to use GPU 0, and the 16 workers were ended at 12:26 (each checked first: own user, no parent, `val.py`). GPU 0 is empty since, GPU 2 has 5.2 GB more, and 43 GB of RAM and the full swap came back.

**GPUs from 11 Nov 12:30 (the user's instruction: use GPU 0; keep checking GPU 1 and use it as soon as it empties).**
- **GPU 0, design 5 on design 3 (o5b), the variant the dev rule gives (`work_dirs/queues/pb_o5b_gpu0.sh`):** its smoke test, then 25%, 6 epochs, one sample per step with gradients accumulated over 2 steps, each epoch scored beside it on GPU 0. Its evaluation waits on the same GPU (`G=0 pb_o5_eval.sh o5b`).
- **GPU 2:** the canvas test's training, design 4's other scenes, then the canvas test's evaluation. After both evaluations the other variant of design 5 trains there (`pb_o5_v4.sh`: the following layers on design 4, o5), as the extra run. Reason to run it at all: design 4's learned painting lost on buses and trucks, the classes with the least precise boxes, and the following layers correct the boxes it paints from.
- **GPU 1 (another user's training):** the watcher now looks every minute and confirms after 30 s (`gpu1_watch.sh`, re-tested against the stand-in `nvidia-smi`). Its queue holds o5b (skipped once GPU 0 holds it) and o5 (`gpu1/30_o5.sh`); a lock per variant keeps two GPUs from training the same one.
- `o5_run.sh` now takes GPU 0 and scores each epoch on the training's own GPU.

**GPU 1 emptied on 11 Nov 14:13, and the queues since 18:00.**
- **GPU 1:** the other user's training ended; the watcher saw the empty GPU at 14:13, skipped o5b (held by GPU 0) and started the other variant of design 5 (o5, the following layers on design 4). Its smoke test passed (the trunk's forecast unchanged, 8 steps with gradients in every trained group, peak memory 14.0 GB) and the training runs since 14:17, to about 08:00 on 12 Nov. Its evaluation follows on the same GPU (`gpu1/40_o5_eval.sh` runs `pb_o5_eval.sh o5`, the script fixed before either variant trained), if GPU 1 is still empty then.
- **First epoch scores on the watch's 300 samples** (trunk mIoU at 0 s 25.6 for both, the guard is 23.6): o5b on GPU 0 at 15:38, VPQ 11.8, merged mIoU 31.3 / 28.8 / 26.6 / 24.9; o5 on GPU 1 at 17:29, VPQ 11.1, merged mIoU 29.5 / 27.2 / 24.9 / 23.4.
- **GPU 2's queue for o5 (`pb_o5_v4.sh`)** will find o5 held by GPU 1 once the canvas test's evaluation ends, and train nothing.
- **GPU 2, a control run in its place (`work_dirs/queues/pb_o3c.sh`, `configs/panobench/o3c_design3_control_pb.py`; written at 18:00, before o5b or o5 had an evaluation):** design 3 trained again with the recipe of designs 4 and 5. o3-pb trained on two GPUs with one sample each; o4, o5 and o5b train on one GPU with gradients accumulated over 2 steps and a warm-up of 1000 steps. The config is o5b's without the following layers (checked: the two configs differ in `follow_reach` only), the seed is 0 as in every run. It starts when the canvas test's evaluation has ended, takes about 17 hours, and is then evaluated on all val with two decodings, the trained one (thing claims by mask, the hand rule at 0.5) and the claims alone; no decode option is chosen.
  - **What it is read for, fixed before it trains:** o5b against o3c, both as trained, on PanoBench's set, the dev scenes and the other scenes, is what the following layers add. o3c against o3-pb (claims alone 11.64 / 20.55, with the rule 12.02 / 21.59) is how far the scores move between two trainings of design 3; a difference between designs below that is not a result.
  - The gate itself is unchanged (r1's 10.9 / 20.9 on PanoBench's set).
- **Design 5's evaluation in three ranges (`pb_o5_eval_v2.sh` replaced `pb_o5_eval.sh` at 18:07, while that one was still waiting for the training):** one process decodes six to eight decodings at about 9 s per sample, limited by one CPU core, which put the gate's verdict at the late afternoon of 12 Nov. The dev scenes and the other scenes now each run as three ranges side by side on the training's GPU, which brings it to about noon. The decodings, the choice on dev and the scores are unchanged. The range function was run against a stand-in for python: three ranges that join without a gap, each with all decodings, and one failing range ends the evaluation.
- **Design 5's stop rule, from the training logs at 18:04 (the matched tokens' centre error at 0 s on training samples, before and after the following layers, per third of an epoch):**

  | | Epoch 1 | Epoch 2 |
  |---|---|---|
  | o5b, decoder's boxes (m) | 0.96 / 1.02 / 1.03 | 1.01 / 1.02 / 1.02 |
  | o5b, corrected boxes (m) | 0.93 / 0.93 / 0.93 | 0.90 / 0.91 / 0.90 |
  | o5b, cut | 3.3% / 8.5% / 10.0% | 10.8% / 11.1% / 11.7% |
  | o5, cut | 2.9% / 8.2% / 10.3% | 10.9% (first third) |

  The cut stands at 11.7% near the end of o5b's epoch 2, below the 15% the rule asks for, and it grows by about half a point per third. The corrected boxes' error barely falls (0.93 to 0.90 m); a part of the cut is the decoder's own boxes getting worse (0.96 to 1.02 m). The plan states the rule on val, so both variants' epoch 2 checkpoints are scored with `eval_boxes.py` on the first 1000 val samples (`work_dirs/queues/pb_o5_stoprule.sh`, on GPU 2 beside the inference there; `eval_boxes_e2.log` in each run's folder).
- **The stop rule on val, o5b after epoch 2 (11 Nov 18:37; `o5b-pb/eval_boxes_e2.log`, the first 1000 val samples): it fails.**

  | 0 s boxes, epoch 2 | mAP (9 classes) | mATE (true positives at 2 m) | Forecast centre error at 1 / 2 / 3 s |
  |---|---|---|---|
  | The decoder's boxes | 32.3 | 0.891 m (16,773) | 1.17 / 1.57 / 2.01 m |
  | After the following layers | 34.1 | 0.871 m (16,991) | 1.17 / 1.59 / 2.04 m |

  - The corrected boxes cut the centre error by **2.2%**; the rule asks for 15%. On the training log the cut over the last third of epoch 2 is 11.5%, also below. The second layer adds almost nothing to the first (follow loss 0.886 after it, 0.889 before).
  - The two measures differ: the training log takes every matched token at any distance, mATE the detections within 2 m of a true box. The premise of design 5 is precision below half a metre, which is mATE's side, and there the boxes moved by 2 cm. The future centres did not improve at all.
  - **o5b was stopped at 18:38, in its third epoch,** the way its watchdog stops a run (`stopped`, the training's process group ended; GPU 0 emptied, no worker left behind). Epochs 1 and 2 are kept and `train.py` can resume from them. Its watch scores on the 300 samples were VPQ 11.8 and 12.8 after epochs 1 and 2. It has no evaluation, so design 5 ends without a gate verdict: **design 5 as built does not make the tokens' boxes more precise on val.**
  - **o5 (on design 4, GPU 1), the same check after its epoch 2 (20:35; `o5-pb/eval_boxes_e2.log`): it fails too.** mATE 0.897 m for the decoder's boxes and 0.869 m after the following layers, a cut of **3.2%**; mAP 32.4 and 34.3; the forecast centres again unchanged (1.21 / 1.66 / 2.14 m against 1.20 / 1.66 / 2.15 m). Stopped at 20:36 in its third epoch, the same way; epochs 1 and 2 are kept (watch scores VPQ 11.1 and 11.4). Design 5 ends here, for both variants.
- **The control run moved to GPU 0 at 18:40 (`G=0 pb_o3c.sh`),** at once in place of after the canvas test's evaluation on GPU 2. With o5b stopped its first reading (what the following layers add) falls away; the second stands (how far the scores move between two trainings of design 3, here also between the two recipes), and the full design 6 will train with this recipe too.

**Design 6's test: an object canvas for the forecast (11 Nov; `models/panoptic/object_canvas.py`, `configs/panobench/o6t_canvas_test_pb.py`).**
- **Question:** does the dense forecast improve when it sees the tokens' boxes? It is the premise of design 6 and was not measured before.
- **Setup:** o3-pb's model is frozen whole (trunk, refiner, tokens). The tokens' boxes of every frame are drawn into a BEV canvas, each in its frame's ego frame (`ObjectTokenHead.token_boxes`, `box_canvas`). A second stage of the refiner reads the refiner's BEV features, the canvas and the frame's time, and adds a correction to the occupancy and class logits (`CanvasStage`: a 3 × 3 stem, three residual blocks, a 1 × 1 layer that starts at zero).
- **The canvas, 15 channels per BEV cell:** per object class the best score of that class's boxes on the cell; and of the surest box on the cell its coordinates along its length and width (−1 to 1), its bottom and top, and its existence probability. A token is drawn at a score of 0.1 and an existence of 0.3 or more. A footprint smaller than a cell is widened to the cell's diagonal, so a cone always marks the cell it stands in.
- **Control:** two copies of the stage train on the same steps. Arm `canvas` reads the canvas, arm `ctrl` reads zeros in its place. The canvas's gain is `canvas` over `ctrl`, not a second stage's or six more epochs'. The two arms share the gradient clipping (norm 0.1 over all trained parameters), which scales both arms' steps by the same factor.
- **Not controlled:** the tokens trained on the samples the stage trains on, so their boxes are better there than on val. If the canvas arm fails, the tokens' box quality on training samples against val tells whether this is why.
- **Tests (`tests/test_object_canvas.py`, 12):**
  - One box's canvas against hand-computed cells and values, at two headings.
  - Twelve yawed, overlapping boxes against a cell-by-cell loop written apart from the code, with a token below each threshold.
  - A 0.4 m cone marks the cell of its centre at 200 random places and headings.
  - An untrained stage returns the refiner's logits exactly; only arm `canvas` reads the canvas; each frame gets its time; the output's heights and classes land where the refiner reads them.
  - The losses are the refiner's on each arm's logits, and no gradient reaches the frozen features.
  - Trained on a new random scene every step, where the refiner calls everything free, arm `canvas` finds the objects of 30 scenes drawn afterwards (IoU 0.91 to 0.95 over five seeds, the right class on 99% of their voxels); arm `ctrl` stays at 0. The labels are computed in the test from the boxes.
  - `token_boxes` against hand-computed boxes under ego motion and turning, and against what `predict` saves; the score carries a quality head's quality.
- **Mutation check:** 19 plausible bugs put in one at a time (canvas transposed, length and width swapped, no widening, thresholds ignored, the weakest box's channels, bottom and top swapped, every frame drawing the 0 s boxes, sample-major stacking, `ctrl` reading the canvas, the sample's time, heights and classes swapped, a non-zero start, features not detached, one arm untrained, boxes left in the current ego frame, existence without the sigmoid, score without the quality). All 19 failed a test.
- **Smoke test on GPU 2 (`work_dirs/queues/pb_smoke_o6t.sh`, `smoke_e2e.py --loose`):** o3-pb's checkpoint in the new config reproduces o3's saved classes and IDs on the first val samples, decoded on o3's own forecast and on each arm of the untrained stage (0.000% differ, three times). The training check first ran out of memory, because the RayPQ run held 12 GB of GPU 2 at that moment; run again once RayPQ had ended (`pb_o6t_retry.sh`), it passed: gradients in the stage only (at step 0 in each arm's last layer, as a zero start gives), both arms at the refiner's own losses (occupancy 0.066, class 0.151), peak memory 5.2 GB.
- **Restarted at 08:20, 9 minutes into the training and before any output (`pb_o6t_restart.sh`):** the first log lines showed the two arms' losses but not the refiner's own, so they could not show what an arm had gained. The stage now also logs the refiner's losses on the same samples (`base.refine_occ`, `base.refine_cls`, not trained). Nothing else changed; the stopped run's logs are in `work_dirs/panobench/o6t-pb-aborted`. Step time 0.68 s, so about 8.5 hours for the 6 epochs.
- **Run (`work_dirs/queues/pb_o6t.sh`, `work_dirs/panobench/o6t-pb`):** 25%, 6 epochs, as design 4's run (one sample per step, gradients accumulated over 2 steps), on GPU 2 beside design 4's evaluation: the model is frozen, so it needs about an evaluation's memory, and the evaluation leaves the GPU mostly idle.
- **Evaluation and rule, fixed before the run had any output (`work_dirs/queues/pb_o6t_eval.sh`):**
  - Dev scenes, five decodings on the same forward passes, all with o3's claims: arm `canvas`; arm `ctrl`; no second stage (must give o3's dev scores, 10.16 / 20.01); both arms with the hand paint rule.
  - **The premise holds on dev if arm `canvas` beats arm `ctrl` by 0.5 points or more in both:** object IoU (the mean over the 10 object classes of their IoU averaged over 1 to 3 s, PanoBench's forecast metric), and the VPQ a perfect grouping of the forecast's voxels would reach (`baselines.py ub`).
  - Only then the other scenes for both arms; it holds overall if both differences are also above zero there. Then the full design is built; otherwise design 6 ends here.
  - For reference, on PanoBench's whole set: object IoU over 1 to 3 s is 20.56 for r1, 21.05 for o3's claims and 22.04 for o3 with the paint rule; r1's VPQ under perfect grouping is 30.8.
- **Epoch 1's training losses (11 Nov 09:45; means over the last third of the epoch, the refiner's own loss on the same samples as reference):** the class loss is 0.2142 for the refiner, 0.2137 for arm `ctrl` and 0.2113 for arm `canvas`; the occupancy loss 0.0992 / 0.0991 / 0.0983. So a second stage alone gains almost nothing, and the canvas gains about five times as much, growing through the epoch (class loss below the refiner's by 0.0005, 0.0018, 0.0029 over the three thirds). These are losses over all voxels on training samples, where the tokens' boxes are at their best; the verdict is the dev evaluation's. Epochs 2 and 3 continue the same way: the canvas arm's class loss is below the refiner's by 0.0041 and 0.0049 (last third of each epoch), the control's by 0.0007 and 0.0010; the occupancy loss by 0.0011 and 0.0012 against 0.0002.
- **Verdict on the dev scenes (11 Nov 18:36; `o6t-pb/dev/verdict.log`): the premise holds.**

  | Dev scenes (1,206 samples), all with o3's claims | VPQ | OccSTQ | OccSQ | Object IoU, 1 to 3 s | VPQ under perfect grouping |
  |---|---|---|---|---|---|
  | No second stage (o3's forecast) | 10.16 | 20.01 | 27.35 | 18.41 | 28.36 |
  | Arm `ctrl` | 10.18 | 20.01 | 27.38 | 18.43 | 28.27 |
  | Arm `canvas` | **10.99** | **21.15** | 28.07 | **19.39** | **29.76** |
  | Arm `ctrl` with the hand paint rule | 10.66 | 20.95 | 28.07 | 19.44 | |
  | Arm `canvas` with the hand paint rule | **11.08** | **21.69** | 28.37 | 19.91 | |

  - **The rule:** arm `canvas` beats arm `ctrl` by 0.96 points of object IoU and by 1.50 points of VPQ under perfect grouping; 0.5 was needed in both. The other scenes run now for both arms (about 22:30); the premise holds overall if both differences are above zero there.
  - **The checks inside the table hold:** without the second stage the scores are o3's own on dev (10.16 / 20.01), and arm `ctrl` with the rule gives o3 with the rule (10.66 / 20.95 against 10.65 / 20.96). A second stage alone, with six more epochs, changes nothing (arm `ctrl`: +0.02 / 0.00).
  - **Beyond the rule:** the frozen tokens' claims on the corrected forecast gain 0.81 VPQ and 1.14 OccSTQ, and the paint rule still adds on top. The smaller margin over r1 on dev (9.56 / 19.88) is +1.27 for arm `canvas` and +1.52 with the rule, against +1.08 for o3 with the rule, the best so far. These two rows were not part of the rule, and this model had twelve epochs in two stages, so it is not a gate candidate as it stands; the full design trains tokens and canvas together in six.
- **Verdict on the other scenes (11 Nov 21:14; `o6t-pb/rest/verdict.log`): the premise holds there too, so it holds overall and the full design trains.**

  | Other scenes (4,813 samples), o3's claims | VPQ | OccSTQ | OccSQ | Object IoU, 1 to 3 s | VPQ under perfect grouping |
  |---|---|---|---|---|---|
  | Arm `ctrl` | 12.05 | 20.67 | 29.83 | 21.61 | 31.23 |
  | Arm `canvas` | **12.60** | **21.75** | 30.54 | **22.68** | **32.97** |

  - Arm `canvas` beats arm `ctrl` by 1.06 points of object IoU and 1.74 of VPQ under perfect grouping (above zero was needed), a little more than on dev (0.96 / 1.50). Arm `ctrl` again equals o3's claims there (12.03 / 20.66).
  - With the frozen tokens' claims the canvas adds 0.55 VPQ and 1.08 OccSTQ on the other scenes (0.81 and 1.14 on dev).
- **The test's two arms on PanoBench's whole set (11 Nov 22:26, CPU; `work_dirs/queues/pb_o6t_whole.sh`, `o6t-pb/all/`). A reference for design 6, not a gate candidate: o3's six epochs frozen, then six more for the stage.**

  | PanoBench's set (5,119 samples), frozen o3 with a second stage | VPQ | OccSTQ (AQ, SQ) | Forecast mIoU / IoU, 1 to 3 s |
  |---|---|---|---|
  | r1 (the gate) | 10.91 | 20.89 | 27.71 / 64.81 |
  | Arm `ctrl`, o3's claims | 11.66 | 20.57 (14.38, 29.41) | 28.10 / 65.30 |
  | Arm `canvas`, o3's claims | 12.26 | 21.66 (15.58, 30.11) | 28.75 / 65.50 |
  | Arm `ctrl` with the paint rule | 12.04 | 21.59 (15.51, 30.05) | 28.69 / 65.14 |
  | Arm `canvas` with the paint rule | **12.50** | **22.30** (16.36, 30.40) | **29.05** / 65.41 |

  - **The canvas adds 0.60 VPQ and 1.09 OccSTQ with the claims, and 0.46 and 0.71 with the paint rule on top.** With both, the frozen model is 1.59 VPQ and 1.41 OccSTQ above r1, the highest scores so far (other scenes 12.90 / 22.42, dev 11.11 / 21.70).
  - **Per class (claims, `ctrl` to `canvas`):** car 30.9 to 32.4, truck 23.0 to 23.9, bus 26.0 to 26.8, barrier 8.3 to 8.9, pedestrian 0.8 to 1.5, traffic cone 0.7 to 1.4. The paint rule then lifts pedestrians and cones to 2.4 and 2.7.
  - **Checks:** arm `ctrl` gives o3's scores with the claims (11.64 / 20.55) and with the rule (12.02 / 21.59). The rule applied by the tool to arm `canvas` gives on dev what the head's own rule gave there (11.11 / 21.70 against 11.08 / 21.69).
  - The paint rule was applied by `baselines.py b3 --paint new` to the saved claims and o3's boxes, as o3 with the rule was made.
- **Design 6 and its control started at 21:15:** o6 on GPU 2 (`pb_o6_gpu2.sh`), o6c on GPU 1 (the watcher, `gpu1/50_o6c.sh`), each with its smoke test first; about 17 hours of training, then the evaluation on the same GPU.
- **First steps (21:35; all three runs see the same samples in the same order, their refiner losses agree to the third digit):** both smoke tests passed (four checks each). A step takes 1.55 s for o6 and 1.58 s for o6c against 1.37 s for o3c, so the trainings end at about 16:30 on 12 Nov; memory 14.5 GB. At step 300 the second stage's losses are already below the refiner's own in both runs, and by the same amount: occupancy 0.184 with the canvas and 0.184 without, against the refiner's 0.228; class 0.761 and 0.767 against 0.830. **Here the refiner starts untrained, so early on a second stage helps as added depth, with or without the canvas;** in the test the refiner was trained and a blind stage added nothing. What the canvas adds can only be read from o6 against o6c.
- **Side effect:** design 5's training on GPU 2 (`pb_o5_v2.sh`) waits until 17 GB are free there, so it starts after this test and its dev evaluation, a few hours after design 4's evaluation ends.

**Design 6, the full design, built on 11 Nov after the dev verdict (`CanvasStage.joint_refined`, `configs/panobench/o6_object_canvas_pb.py`). It trains only if the test also holds on the other scenes.**
- **What trains together:** design 3 (o3: trunk, refiner, tokens, from o1b-pb) plus the canvas stage of the test, in one run of 6 epochs.
  - The trunk, the refiner and the tokens train as in o3.
  - The stage reads the refiner's BEV features and logits, detached, beside the canvas of the tokens' current boxes, and trains on the refiner's losses on its corrected logits (`canvas.loss_refine_occ`, `canvas.loss_refine_cls`).
  - The canvas is drawn without a gradient, so the stage's losses do not reach the tokens.
  - The tokens' masks train on the corrected forecast's voxels and claim them at test time. As in o3 their gradient does not reach the refiner or the stage (`refiner_grad` 0).
  - The tokens' decoder runs once per step: its output serves the canvas and then the head's losses (`outs['obj_decoded']`).
- **Left out against the plan:** the plan also drew the tokens' features into the canvas. The test held with boxes, classes and existence alone, so the first run adds nothing untested; features can follow as a variant if this one passes.
- **Controls, same recipe (one GPU, gradients accumulated over 2 steps), seed and decoding:**
  - o3c: no second stage (running on GPU 0). o6's config equals o3c's plus the stage (checked).
  - o6c (`o6c_blind_stage_control_pb.py`): the stage reads zeros in place of the canvas. What o6 gains over it is the canvas's, not a second stage's.
- **Tests (`tests/test_object_canvas.py`, 3 new, 15 in the file; 60 pass with the token head's and the refiner's files):**
  - The stage's joint losses: untrained, they are the refiner's own losses and logits, under names mmdet sums, for the test arm only, with no gradient into the refiner's features. With a trained last layer the logits equal a forward pass on the tokens' canvas computed apart, and another box gives another correction.
  - The joint step with a real head (image sampling stubbed): the decoder runs once; the head reads the stage's forecast of its own boxes, not the refiner's forecast and not a blind stage's; that reading has no gradient at `refiner_grad` 0 and has one at 1; the stage's losses reach neither the refiner nor the tokens; the head's losses train the tokens through the one decoder pass.
  - The detector's order of calls, every part replaced by a recorder: the refiner's features once, its loss, the stage's joint step with the head's `refiner_grad`, then the head's loss on what the stage left. Without a stage the head reads the refiner's own forecast as before.
- **Mutation check (on a copy of the code, so no running job could import a broken file):** 15 plausible bugs, one at a time. 14 failed a test at once: the stage seeing no box, the head reading the refiner's forecast or other features, features not detached, the decoder's pass not kept or ignored, loss names mmdet does not sum, the wrong arm, the head's gradient always on, frames miscounted, and four in the detector (the step never run, its forecast overwritten, `refiner_grad` ignored, one frame's labels). The 15th, drawing the canvas with a gradient, changed nothing, because `token_boxes` itself runs without gradients; with that guard removed as well the test fails.
- **Run (`work_dirs/queues/o6_run.sh <o6|o6c> <gpu>`, written at 18:58, before the verdict on the other scenes):** it trains nothing unless the canvas test holds on dev and on the other scenes. Then a smoke test of four checks (o3-pb's checkpoint through this config's test path reproduces o3's saved classes and IDs, on the refiner's forecast and on the untrained stage's; the trunk's forecast; 8 training steps under 18 GB), the 25% run as o3c's, and the evaluation on the same GPU. o6 waits for GPU 2 (`pb_o6_gpu2.sh`), o6c for GPU 1 (`gpu1/50_o6c.sh`, when GPU 1 is empty).
- **Early check of the test path (19:07, GPU 2, inference only; `work_dirs/panobench/smoke/o6_repro_early.log`):** o3-pb's checkpoint through o6's config, on the untrained stage's forecast and on the refiner's own, and through o6c's config, gives o3's saved classes and IDs on the first val samples (0.000% of a frame's voxels differ, three times). The training path has its smoke test on the GPU just before the run.
- **Early smoke test of the training path (20:43, on GPU 1 while it was empty; `smoke/o6_object_canvas_pb_train_early.log`, `smoke/o6c_blind_stage_control_pb_train_early.log`):** passed for o6 and o6c. The trunk's forecast is unchanged (0.000%); 8 steps give finite losses and a gradient in every trained group of the trunk, the refiner and the tokens; in the stage the gradient is in the last layer only at step 0 (2 of 23 parameters), and the stage's losses equal the refiner's there (0.783 / 2.912), both as a zero start gives. Peak memory 14.7 GB (16.7 GB reserved), so an epoch's score fits beside the training.
- **Evaluation and rule, fixed before either trained (`work_dirs/queues/pb_o6_eval.sh`):** five decodings on the dev scenes: as trained (the stage's forecast, thing claims by mask, the hand rule at 0.5); the claims alone; the stage switched off (the refiner's own forecast, with the rule); the rule at 0.3 and at 0.7. The one with the largest smaller margin over r1 on dev is chosen; then the other scenes with the chosen one, the trained one and the claims alone. The gate is unchanged. Read beside it: o6 against o6c and against o3c with the same decoding on the same scenes.

**The control run o3c (12 Nov 14:00; `work_dirs/panobench/o3c-pb`): design 3 trained a second time, with the one-GPU recipe. It clears the gate again, and it shows how far the scores move between two trainings.**

| VPQ / OccSTQ | o3-pb (two GPUs) | o3c (one GPU, gradients accumulated) | Difference |
|---|---|---|---|
| Dev scenes, claims alone | 10.16 / 20.01 | 10.16 / 19.79 | 0.00 / −0.22 |
| Dev scenes, with the paint rule | 10.65 / 20.96 | 10.77 / 20.92 | +0.12 / −0.04 |
| Other scenes, claims alone | 12.03 / 20.66 | 11.59 / 20.62 | −0.44 / −0.04 |
| Other scenes, with the paint rule | 12.40 / 21.71 | 12.12 / 21.70 | −0.28 / −0.01 |
| PanoBench's set, claims alone | 11.64 / 20.55 | 11.28 / 20.48 | −0.36 / −0.07 |
| PanoBench's set, with the paint rule | 12.02 / 21.59 | **11.81 / 21.57** | −0.21 / −0.02 |

- **Gate:** o3c with the paint rule passes it as o3-pb did: 11.81 / 21.57 against r1's 10.91 / 20.89 on PanoBench's set, 12.12 / 21.70 against 11.25 / 21.10 on the other scenes, 10.77 / 20.92 against 9.56 / 19.88 on dev (smaller margin +1.04; o3-pb's was +1.08). No decode option was chosen for this run. So "design 3 with the paint rule clears the gate" holds for two trainings.
- **The spread, from this one pair:** VPQ moves by 0.2 to 0.4 on PanoBench's set and by up to 0.44 on a split; OccSTQ by 0.02 to 0.07 on the set and by up to 0.22 on a split. OccSTQ is the steadier of the two. The pair differs in the recipe as well as in the run, so a second seed of o3c trains on GPU 0 since 14:03 (`work_dirs/queues/pb_o3c_seed.sh 1`, `o3c-s1-pb`; the same config, recipe and evaluation, `seed=1`).
- **Other metrics, o3c against o3-pb:** forecast mIoU / IoU over 1 to 3 s with the rule 28.59 / 64.98 against 28.65 / 64.98, claims alone 27.93 / 65.12 against 28.05 / 65.13. RayPQ at 1 / 2 / 4 m with the rule 12.45 / 17.57 / 21.07 against 12.50 / 17.76 / 21.25, claims alone 11.64 / 16.26 / 19.52 against 11.84 / 16.54 / 19.80. Per class with the rule: car 30.3 (30.5), truck 22.5 (22.8), bus 25.2 (25.8), barrier 9.0 (8.7), pedestrian 2.6 (2.4), traffic cone 2.6 (2.5). ID switches 120 with the rule, 102 without.
- **What it says about the earlier verdicts:**
  - Design 4 (11.56 / 20.71 with its best decoding, trained with o3c's recipe): its VPQ is within the spread of o3c with the rule (−0.25), its OccSTQ is 0.86 below, far outside it. The verdict stands.
  - The canvas test compares two arms on the same frozen model, trained on the same steps, so this spread does not enter its differences (+0.46 VPQ and +0.71 OccSTQ with the rule on PanoBench's set).
  - For design 6: o6, o6c and o3c share the recipe, the seed and the data order. A VPQ difference below about 0.4 between them is not a result; an OccSTQ difference of 0.3 or more is.
- **Epoch scores on the watch's 300 samples at epoch 5 (a hint only):** merged mIoU at 0 to 3 s 33.5 / 31.2 / 28.8 / 26.6 for o6, 33.0 / 30.4 / 27.7 / 25.7 for o6c and 32.8 / 29.9 / 27.2 / 25.3 for o3c; PQ of the objects 15.9 / 14.3 / 13.4 / 11.8, 16.0 / 13.5 / 12.8 / 11.3 and 15.5 / 13.3 / 12.5 / 11.6.

**RayPQ of design 3 with the paint rule (11 Nov).** GPU 1's first job ran on GPU 2 instead, since GPU 1 did not free. Two attempts failed: the job lacked the conda paths the ray caster's compiler needs (fixed in `gpu1/10_raypq_small05.sh`), and RayPQ scores all 6,019 val samples at 0 s while the rule's output was saved for the 5,119 forecast samples. `pb_raypq_small05_all.sh` ran the rule on every val sample (`o3-pb/rules/preds_small05_all`; the 5,119 forecast samples' files equal the scored ones, 0 differ) and then RayPQ.

| RayPQ at 0 s, all 6,019 val samples | r1 | o3's claims | o3 with the paint rule |
|---|---|---|---|
| RayPQ at 1 / 2 / 4 m | 11.60 / 16.46 / 20.09 | 11.84 / 16.54 / 19.80 | **12.50 / 17.76 / 21.25** |
| RayPQ of the object classes at 2 m | 12.05 | 12.19 | 14.09 |
| RayIoU at 1 / 2 / 4 m | 33.96 / 40.11 / 44.09 | 33.89 / 39.92 / 43.86 | 35.53 / 42.60 / 46.83 |
| Pedestrian / traffic cone / motorcycle / bicycle at 2 m | 0.8 / 1.6 / 8.7 / 8.3 | 1.2 / 1.8 / 7.6 / 8.8 | 9.7 / 6.7 / 10.9 / 10.2 |
| Car / truck / bus at 2 m | 35.5 / 21.4 / 24.5 | 36.6 / 21.5 / 25.3 | 36.6 / 21.6 / 25.3 |

- The rule's gain is larger under RayPQ than under VPQ: +1.3 at 2 m over r1, almost all from the small classes (pedestrian 0.8 to 9.7), with the vehicles unchanged. Along a camera ray a small object counts once it is hit within the tolerance, where VPQ asks for half of its voxels.
- PanoBench's paper reports 16.5 at 2 m for its best baseline (SparseOcc); o3 with the rule is at 17.76 with 25% of the data.

**Design 6's verdict (12 Nov 18:30; `work_dirs/panobench/o6-pb`, `o6c-pb`): it passes the gate, and the canvas is what does it.** The full design, trained in one run of 6 epochs at 25%, with the decoding chosen on the dev scenes by the rule fixed before training (for o6 the trained one: the stage's forecast, thing claims, the paint rule at 0.5):

| VPQ / OccSTQ | Design 6 (o6) | Blind-stage control (o6c) | Design 3 control (o3c) | r1 (the gate) |
|---|---|---|---|---|
| PanoBench's set, trained decoding | **12.37 / 22.34** | 11.96 / 21.56 | 11.81 / 21.57 | 10.91 / 20.89 |
| Other scenes | 12.71 / 22.45 | 12.31 / 21.69 | 12.12 / 21.70 | 11.25 / 21.10 |
| Dev scenes | 11.15 / 21.74 | 10.80 / 20.92 | 10.77 / 20.92 | 9.56 / 19.88 |
| PanoBench's set, claims alone | 12.12 / 21.63 | 11.37 / 20.49 | 11.28 / 20.48 | |
| OccAQ / OccSQ, trained decoding | 16.40 / 30.42 | 15.54 / 29.91 | 15.54 / 29.95 | |
| Forecast mIoU / IoU, 1-3 s | 29.04 / 65.26 | 28.55 / 64.82 | 28.59 / 64.98 | |
| RayPQ at 1 / 2 / 4 m, 0 s | 12.93 / 18.08 / 21.69 | 12.61 / 17.74 / 21.41 | 12.45 / 17.57 / 21.07 | |

- **Gate:** 12.37 > 10.9 and 22.34 > 20.9 on PanoBench's set, and above r1 on the other scenes (12.71 / 22.45 against 11.25 / 21.10). Design 6 is the best model so far and the second that passes, after design 3 with the paint rule.
- **The canvas, not the depth:** with the same decoding on the same scenes o6 is +0.41 VPQ and +0.78 OccSTQ above its blind-stage control and +0.56 / +0.77 above the design 3 control; the blind stage itself adds nothing (+0.15 / -0.01 over o3c). The OccSTQ gain is far outside the run-to-run spread (under 0.1 on the whole set, up to 0.22 on a split) and holds on both splits (+0.82 dev, +0.76 other scenes). The VPQ gain is at the edge of the spread (about 0.4) on the whole set; it has the same sign on both splits (+0.35, +0.40).
- **Where:** OccAQ +0.86 and OccSQ +0.5; per class (VPQ, o6 against o3c) car 32.3 / 30.3, truck 23.7 / 22.5, bus 26.4 / 25.2, trailer 10.0 / 9.1, barrier 9.5 / 9.0; the small classes do not move (pedestrian 2.7 / 2.6, cone 2.2 / 2.6).
- **Against the two-stage reference** (o6t: frozen o3 plus the stage, 12 epochs in two trainings, 12.50 / 22.30): the joint training reaches the same level in one 6-epoch run (12.37 / 22.34).
- **Decodings on dev** (`o6-pb/dev/choice.log`): trained 11.15 / 21.74, claims alone 10.97 / 21.08, stage switched off 10.79 / 20.97, rule at 0.3 11.10 / 21.89, at 0.7 11.13 / 21.62. For o6c the rule chose the paint rule at 0.3 (dev 10.67 / 21.15; whole set 11.83 / 21.79); the table compares the trained decoding in every column.
- **Open:** one training per variant. The seed repeat of o3c (running on GPU 0) gives the spread without the recipe change; a second o6 has not been trained.

### Motion: design 7, moving tokens (12 Nov, the user's idea)

**The request (12 Nov):** predict motion from one frame to the next, of the trunk's anchors or of the object tokens, over the initial and the forecast frames; try it on an end-to-end design and on the best model.

**Which motion: the object tokens', not the anchors'.** An anchor is not tied to an object: the same anchor index in two frames is two separate queries that share a start, no label says where "this anchor" should be a second later, and the two earlier designs that tied anchors across frames (d1, f1) lost to the refiner on its own. A token is one object in every frame, the labels give its box in every frame, and both models that pass the gate decode from the tokens' boxes: the claims and the paint rule in design 3, and also the canvas, and through it the forecast itself, in design 6.

**What the tokens' forecasts are worth today** (design 3's tokens on the dev scenes, the true positives at 2 m; `tools/panoptic/analysis/motion_check.py`; 26% of the matched objects move, 22% of the vehicles):

| Mean BEV centre error at 1 / 2 / 3 s (m) | The head's forecast | The 0 s box kept | The token's own velocity | The true velocity | The true motion |
|---|---|---|---|---|---|
| Standing vehicles (8,159) | 0.85 / 0.95 / 1.05 | 0.78 / 0.79 / 0.80 | 0.93 / 1.16 / 1.39 | 0.83 / 0.91 / 1.02 | 0.77 |
| Moving vehicles (2,284) | 2.69 / 5.24 / 7.81 | 6.60 / 12.61 / 17.85 | 2.36 / 4.93 / 8.13 | 1.04 / 2.34 / 4.71 | 0.80 |
| Standing riders and pedestrians (2,179) | 1.03 / 1.15 / 1.28 | 0.95 / 0.98 / 0.99 | 1.04 / 1.24 / 1.47 | 0.94 / 1.03 / 1.18 | 0.91 |
| Moving riders and pedestrians (2,581) | 1.58 / 2.50 / 3.46 | 1.83 / 3.08 / 4.33 | 1.55 / 2.44 / 3.39 | 0.96 / 1.02 / 1.19 | 0.95 |

- **Standing objects drift.** The head moves standing vehicles by 0.07 / 0.16 / 0.25 m beyond their 0 s error, where keeping the box is right. On PanoBench a box's precision is what finds its object (section 0b, the first table).
- **Moving vehicles go along their heading:** 6.35 m in the first second along it, 0.27 m across. The unknown is one number, the distance along the length.
- **The head's offset is worse than the token's own velocity at 1 s** (2.47 against 2.17 m for moving vehicles) and too short (4.87 m against a true 6.37 m; the token's speed is 5.78 m/s).
- **The speed is the limit for moving objects:** the tokens' velocity is 2.0 m/s off for moving vehicles (the annotated velocity: 0.57), and with the true velocity the error would halve. 10.7% of the moving vehicles have a token speed under 0.5 m/s; 7.3% of the standing ones are above it.
- **The forecast itself loses moving objects** (section 4, RQ3 baseline, 14 Oct): by 3 s 24% of their voxels are still occupied, against 53% for standing ones.

**What motion can buy, without training (12 Nov 19:55; dev scenes, epoch 6 of o6 and o3c; `work_dirs/queues/motion_check.sh`, `work_dirs/panobench/<o6|o3c>-pb/motion/motion.log`).** Two changes to the trained models' decoding, the rest as trained: a hand rule (a token slower than 0.5 or 1 m/s keeps its 0 s box in every frame), and an oracle that is an offline check only (the tokens matched to a true object at 0 s forecast with that object's true motion; their 0 s boxes, masks and existence stay the model's; `tools/panoptic/analysis/motion_oracle.py`):

| Dev scenes, VPQ / OccSTQ (change against as trained) | Design 6 (o6) | Design 3 control (o3c) |
|---|---|---|
| As trained | 11.15 / 21.74 | 10.77 / 20.92 |
| Slow tokens keep their box (below 0.5 m/s) | 11.12 / 21.72 (-0.03 / -0.02) | 10.73 / 20.90 (-0.04 / -0.02) |
| Slow tokens keep their box (below 1 m/s) | 11.12 / 21.71 (-0.03 / -0.02) | 10.73 / 20.90 (-0.04 / -0.03) |
| True motion, standing objects only | 11.32 / 21.93 (+0.17 / +0.20) | 10.92 / 21.07 (+0.15 / +0.14) |
| True motion, moving objects only | 11.60 / 22.63 (+0.45 / +0.90) | 11.12 / 21.53 (+0.35 / +0.61) |
| True motion, every matched object | 11.78 / 22.83 (+0.63 / +1.09) | 11.27 / 21.67 (+0.50 / +0.74) |

- **The value is in the moving objects:** perfect motion of the matched tokens is worth at most +0.6 VPQ and +0.7 to +1.1 OccSTQ on dev, and three quarters of it comes from the moving ones (a quarter of the matched objects).
- **The standing drift costs almost nothing:** keeping slow tokens' boxes changes nothing (-0.03), and the oracle for standing objects adds +0.15 to +0.20. So the gain design 7 can have comes from better motion of moving objects, not from its standing rule; decoding 2 of its evaluation (the rule switched off) covers that case.
- **Motion is worth more in design 6 (+0.90 against +0.61 OccSTQ for moving objects)**, because its canvas carries the boxes into the forecast itself. So o7b, design 6 with motion, has the larger ceiling.
- A bound for these models as they decode, not for a retrained one: their masks (and o6's stage) trained on the head's own forecast boxes. The tokens' speed is 2.0 m/s off for moving vehicles, and design 7 only gives the velocity a stronger training signal, so it can reach a fraction of this bound. A gain under +0.3 OccSTQ would not be readable against the spread.

**Design 7** (`ObjectTokenHead(motion=True)`; `CanvasStage(motion=True)` on design 6):
1. **A step per frame in the box's own frame.** In place of an offset from 0 s per future frame, the head gives per frame a step: metres along the box's length, along its width and up, and a turn. A frame's box is the frame before's moved by its step. The first step starts from the token's velocity and each later one from the step before (constant speed and turn rate); the head adds a learned change to each. The steps train on the true boxes of every frame as the offsets did, and their gradient now also reaches the token's velocity (not its centre, size or heading).
2. **A moving logit per token.** It trains on whether the object's true mean speed to its last labelled frame is at least 0.5 m/s. A token below a moving probability of 0.5 stands: it keeps its 0 s box in every frame, in the masks' training, the claims, the paint rule and the canvas alike.
3. **On design 6, two motion channels in the canvas:** on a drawn box, how far its token has come since 0 s; on the cells where a token stood at 0 s, that it has left (it moved 1 m or more, or no longer exists). Where a moving token goes is uncertain; where it stood is known to 0.8 m, so the stage can at least clear what the forecast left behind.
- At the start (the new layers at zero) every token moves at its own velocity, so the run starts from a forecast that is at least as good as the trained head's at 1 s.
- **Not in the design, and why:** nothing new looks at the images, so the speed error of moving objects (the limit above) is only attacked through the stronger training signal on the velocity. Past-frame box targets, which would train the tokens' image sampling on observed motion, need a loader change and are the next step if this one pays.

**Runs** (25%, 6 epochs, the one-GPU recipe and seed of the controls; `work_dirs/queues/o7_run.sh`, evaluation and reading fixed in `pb_o7_eval.sh` before training): `o7` = design 3 with motion, read against o3c (11.81 / 21.57); `o7b` = design 6 with motion and the motion channels, read against o6 (12.37 / 22.34). A gain counts from +0.3 OccSTQ or more than +0.4 VPQ on PanoBench's set with the same sign on both splits.

**First steps (12 Nov 20:22, o7 on GPU 1; 20:28, o7b on GPU 2).** The smoke tests passed: the controls' checkpoints reproduce their saved outputs through today's code (0.000% of the voxels differ), o3-pb's checkpoint through the new configs gives its saved 0 s frame, the trunk is unchanged, and 8 steps train every part (13.6 / 14.8 GB). Step time 1.37 s (o7) and 1.49 s (o7b), as their controls. In the first 500 steps the forecast loss is about 0.30 against the controls' 0.20, and the masks' BCE starts 2 to 3.5 times higher (2.8 at step 100) and falls to 0.9 to 1.2 by step 500 (controls 0.8 to 0.9). The start checkpoint's velocities alone forecast its matched tokens as well as its trained offsets (o1b-pb on dev: 2.31 / 4.82 / 7.98 m against 2.63 / 5.04 / 7.47 for moving vehicles), so the gap is not the centres of good tokens. My reading, not checked: the chain keeps the 0 s heading, which for barriers, cones and pedestrians is off by about 90 degrees (median), and its L1 on the heading's sine and cosine cannot shrink toward zero as the old head's could; and tokens matched to objects they do not hold carry their raw velocity three frames ahead. The epoch scores at epochs 1 and 2 (the watch's 300 samples) are compared with the controls' before anything else is read.

**Epoch 1 (13 Nov 00:00-01:40; hints only).** On the watch's 300 samples both motion runs are below their controls in the forecast frames, level at 0 s:

| Epoch 1, watch samples | Object PQ 0 / 1 / 2 / 3 s | VPQ |
|---|---|---|
| o3c (seed 0) / o3c-s1 (seed 1) | 13.5 / 11.1 / 10.5 / 9.9, 14.5 / 11.7 / 11.3 / 10.3 | 11.4, 12.1 |
| o7 (design 3 + motion) | 13.7 / 10.3 / 9.7 / 8.3 | 10.7 |
| o6 / o7b (design 6 + motion) | 14.0 / 11.1 / 11.2 / 9.9, 14.2 / 11.0 / 10.0 / 9.0 | 11.7, 11.2 |

Diagnosis on the epoch-1 checkpoints (o7 against o3c-s1; `tools/panoptic/analysis/motion_decode.py`):
- **Boxes** (400 dev samples, true positives at 2 m): o7's forecast centres are 1.22 / 1.68 / 2.15 m off against 1.22 / 1.64 / 2.02. Standing vehicles are held better (1.24 against 1.34 m at 3 s); moving vehicles are worse at 2 and 3 s (6.79 against 5.79 m at 3 s): the control's offsets shrink uncertain forecasts, the chain extrapolates the velocity. The motion head has barely moved from zero (mean weight 0.004), so o7's forecast is the velocity's. The gate is right for 87% of moving and 94% of standing vehicles, but its errors cost a lot: a moving vehicle called standing stays at its 0 s box, a standing one called moving drifts 7 m by 3 s.
- **Swapping the forecasts at test time** (300 watch samples): the control decoded with constant-velocity boxes loses only 0.2 VPQ (12.1 to 11.9; object PQ at 3 s 10.3 to 9.9). o7 decoded without its gate gains 0.2 (10.9), and with the old offsets it still carries from its start checkpoint 0.3 (11.0). So most of o7's deficit is in its trained weights, not in the boxes it decodes with: about 0.9 VPQ against the control with the same boxes. The two seeds of the control differ by 0.7 on these samples, so this is at the edge of what one checkpoint can show. Candidates, not checked: the forecast loss now reaches the decoder through the velocity (its gradient there is about ten times the box loss's), and the masks trained on the velocity chain's boxes, which were far off in the first few hundred steps. o7's mAP at 0 s on the 400 dev samples is 26.7 against 28.5.

**Epoch 2 (13 Nov 02:45): both motion runs go on.** Watch samples, object PQ 0 / 1 / 2 / 3 s and VPQ: o3c 14.2 / 11.8 / 11.1 / 10.5, 12.0; o3c-s1 15.3 / 12.0 / 11.9 / 11.0, 12.7; **o7 14.8 / 11.2 / 10.8 / 10.2, 11.9**; o6 15.3 / 12.5 / 12.0 / 11.4, 12.9; **o7b 13.9 / 12.1 / 11.0 / 10.7, 12.0**. o7 has closed most of its epoch-1 gap and sits at the lower control seed; o7b is 0.9 VPQ below o6, on samples where the control's two seeds differ by 0.7 and where o6's own blind-stage control moved from 11.3 at epoch 2 to a final 11.96. Not clearly worse, so the runs are not stopped. The option to keep the velocity out of the forecast loss (`motion_velocity_grad=False`, tested) is ready but not run. Design 6 has one training only, so a second seed of o6 (`work_dirs/queues/pb_o6_seed.sh 1`) follows the design 3 seed repeat on GPU 0: it gives design 6's own spread, against which both its gain over design 3 and o7b's difference from it are read.

**Design 7's verdict (13 Nov 18:13; `work_dirs/panobench/o7-pb`, `o7b-pb`): motion as built changes nothing measurable, on either model.** Both pass the gate; neither differs from its control by more than two seeds of design 3 differ (0.23 VPQ, 0.18 OccSTQ). By the reading fixed in `pb_o7_eval.sh`: no difference.

| VPQ / OccSTQ | o7 (design 3 + motion) | o3c / o3c-s1 | o7b (design 6 + motion) | o6 |
|---|---|---|---|---|
| PanoBench's set, chosen decoding | 11.90 / 21.45 | 11.81 / 21.57, 11.95 / 21.42 | 12.38 / 22.28 | 12.37 / 22.34 |
| Other scenes | 12.26 / 21.54 | 12.12 / 21.70, 12.28 / 21.52 | 12.76 / 22.38 | 12.71 / 22.45 |
| Dev scenes | 10.62 / 20.94 | 10.77 / 20.92, 10.84 / 20.86 | 10.94 / 21.72 | 11.15 / 21.74 |
| PanoBench's set, claims alone | 11.35 / 20.44 | 11.28 / 20.48, 11.51 / 20.37 | 12.17 / 21.58 | 12.12 / 21.63 |
| Forecast mIoU / IoU, 1-3 s | 28.45 / 64.98 | 28.59 / 64.98, 28.55 / 64.93 | 29.02 / 65.29 | 29.04 / 65.26 |
| RayPQ at 1 / 2 / 4 m | 12.57 / 17.70 / 21.25 | 12.45 / 17.57 / 21.07, 12.65 / 17.91 / 21.58 | 12.74 / 17.86 / 21.38 | 12.93 / 18.08 / 21.69 |

- **Decodings chosen on dev:** o7 the gate at 0.7 (every gate setting within 0.03 of the others); o7b no gate (dev 10.94 / 21.72 against 10.84 / 21.72 with it). The standing rule is worth nothing, as the check without training predicted.
- **The boxes** (dev scenes, true positives at 2 m, `o7-pb/dev/motion_check.log`): standing vehicles are held better than the controls' (0.81 / 0.89 / 0.97 m at 1 / 2 / 3 s against o3-pb's 0.85 / 0.95 / 1.05), moving vehicles are not (2.71 / 5.20 / 7.70 against 2.69 / 5.24 / 7.81): the gate freezes the 13% of moving vehicles it calls standing, and the moving ones follow a velocity that is still 1.9 m/s off (o3-pb: 2.0). Ten times the velocity's gradient through the forecast loss cut its error by 5%.
- **Why nothing moved:** the check without training put three quarters of what motion can buy in the moving objects, and what limits them is the speed the tokens read from the images (the annotated velocity would halve their error; section above). Design 7 changes how a speed becomes boxes, not how well the speed is seen, and the standing objects it does hold better were costing almost nothing.
- **What would be needed:** a better speed estimate from the cameras: the 8 input frames span about 3.5 s, and the tokens already sample them along their velocity (SparseBEV's alignment). That is a perception change, not a decoding one, and is not planned without the user.
- The epoch scores on the watch's 300 samples had o7 0.7 to 1.4 VPQ below the controls at epoch 1 and level by epoch 3; at epoch 5 o7 13.6 and o7b 14.2. They were hints, and the final evaluation agrees with neither early reading.

**Tests** (CPU): the chain against hand-computed boxes (a turn, a sideways velocity, frames 0.5 s apart); an untrained head moves at the velocity; the moving targets by hand; the losses vanish on the true motion and have hand-computed values off it, and their gradient reaches the velocity alone; standing tokens keep their box in `token_boxes`, in `predict` and in what the masks train on; on toy scenes it did not train on, the head learns who moves and brings the moving objects' 3 s error from over 4 m to under 1 m; the canvas's motion channels by hand and against a cell-by-cell loop; the test path draws the canvas again for a setting that changes the boxes; a config test ties the head's frame time to the config's forecast frames. **Mutation check (12 Nov, on a scratch copy):** 41 planted bugs (signs and frames of the chain, the gate, the targets, the gradient's reach, the canvas's channels, the cache); 39 failed a test at once, the 2 that did not (the speed rule beside the moving logit; the stage's own threshold for "left") got tests, and all 41 now fail one.

**The seed repeat of design 3's control (13 Nov 09:14; `work_dirs/panobench/o3c-s1-pb`): two trainings that differ in the seed alone differ by at most 0.23 VPQ and 0.18 OccSTQ on any split.**

| VPQ / OccSTQ | o3c (seed 0) | o3c-s1 (seed 1) | Difference |
|---|---|---|---|
| PanoBench's set, with the paint rule | 11.81 / 21.57 | 11.95 / 21.42 | +0.14 / -0.15 |
| Other scenes, with the rule | 12.12 / 21.70 | 12.28 / 21.52 | +0.16 / -0.18 |
| Dev scenes, with the rule | 10.77 / 20.92 | 10.84 / 20.86 | +0.07 / -0.06 |
| PanoBench's set, claims alone | 11.28 / 20.48 | 11.51 / 20.37 | +0.23 / -0.11 |
| Forecast mIoU / IoU 1-3 s, with the rule | 28.59 / 64.98 | 28.55 / 64.93 | |
| RayPQ at 1 / 2 / 4 m | 12.45 / 17.57 / 21.07 | 12.65 / 17.91 / 21.58 | |

- **The seed-only spread is smaller than the recipe-and-seed spread** (o3-pb against o3c: up to 0.44 VPQ). Reading rule from here on, for runs with the one-GPU recipe: differences above about 0.25 VPQ or 0.2 OccSTQ on PanoBench's set exceed what a second seed of design 3 moved. One pair, one design: design 6's own seed repeat (`o6-s1-pb`, started on GPU 0 after this run) checks it for the best model.
- **Design 6's gain holds against both seeds of the control:** +0.56 / +0.77 against seed 0 and +0.42 / +0.92 against seed 1 on PanoBench's set.
- The watch's 300 samples are far noisier than this: the two seeds differed by 0.7 VPQ there at epochs 1 and 2. Epoch scores stay hints.

**Design 6's seed repeat (14 Nov 06:30; `work_dirs/panobench/o6-s1-pb`): design 6 passes the gate again, and its gain over design 3 holds across seeds.**

| VPQ / OccSTQ | o6 (seed 0) | o6-s1 (seed 1) | o3c (seed 0) | o3c-s1 (seed 1) | Mean gain of design 6 |
|---|---|---|---|---|---|
| PanoBench's set, trained decoding | 12.37 / 22.34 | 12.24 / 22.10 | 11.81 / 21.57 | 11.95 / 21.42 | +0.43 / +0.72 |
| Other scenes | 12.71 / 22.45 | 12.60 / 22.21 | 12.12 / 21.70 | 12.28 / 21.52 | +0.46 / +0.72 |
| Dev scenes | 11.15 / 21.74 | 11.01 / 21.54 | 10.77 / 20.92 | 10.84 / 20.86 | +0.28 / +0.75 |
| PanoBench's set, claims alone | 12.12 / 21.63 | 12.01 / 21.40 | 11.28 / 20.48 | 11.51 / 20.37 | +0.67 / +1.09 |

- Seed spread of design 6: 0.13 VPQ and 0.24 OccSTQ on PanoBench's set (design 3: 0.14 / 0.15). Design 6's OccSTQ gain is about three times either spread on every split; its VPQ gain two to three times on the whole set and the other scenes, at the edge on dev.
- o6-s1's forecast mIoU / IoU 28.93 / 65.13 (o6 29.04 / 65.26); RayPQ 12.73 / 17.94 / 21.60 (o6 12.93 / 18.08 / 21.69). Per class VPQ: car 32.1, truck 23.0, bus 26.7, barrier 9.0.
- o7b (design 6 with motion, 12.31 / 22.24 trained, 12.38 / 22.28 chosen) lies between design 6's two seeds.

**Moving, standing and entering objects, per model (13 Nov 20:40; PanoBench's set; `tools/panoptic/analysis/moving_breakdown.py`, `entering_check.py`; tables in `work_dirs/panobench/moving/`).** Each true object of each frame is found (a true positive of PQ) or lands in one of error_breakdown's groups, and is split by its motion over the sample's window, taken from the labels: the centroid of its voxels in global coordinates (the grids are in each frame's ego frame), first against last frame it is in, moving from 0.5 m/s. Barriers and cones, which never move, shift by 0.07 m (median) and 0.29 m (99th percentile) per 0.5 s by this measure.

| Found at 0 / 1 / 2 / 3 s | r1 | o3c (o3c-s1) | o7 | o6 | o7b |
|---|---|---|---|---|---|
| Moving vehicles (about 10,500 per frame) | 57.8 / 20.4 / 9.6 / 5.2 | 60.3 / 20.4 / 9.5 / 5.3 (60.4 / 20.8 / 9.3 / 5.2) | 60.4 / 20.4 / 9.5 / 5.1 | **63.9 / 27.4 / 13.0 / 7.5** | 63.5 / 26.7 / 12.6 / 6.9 |
| Standing vehicles (about 30,000) | 54.0 / 49.1 / 44.3 / 40.8 | 56.2 / 48.6 / 42.8 / 39.0 (56.4 / 48.5 / 42.8 / 39.1) | 56.9 / 48.8 / 43.0 / 39.0 | 57.9 / 50.3 / 44.8 / 41.0 | 57.6 / 49.8 / 44.4 / 40.6 |
| Moving riders and pedestrians (about 10,500) | 0.3 / 0.1 / 0.1 / 0.1 | 5.9 / 2.9 / 1.8 / 1.2 | 5.8 / 2.7 / 1.8 / 1.3 | 5.9 / 3.1 / 1.9 / 1.3 | 6.1 / 2.8 / 1.7 / 1.0 |

- **Design 6's gain is the moving vehicles.** It finds 27.4% of them at 1 s against 20.4% (o3c and r1), and the share the forecast itself misses falls from 61.6% to 52.3% at 1 s (78.0 to 73.0% at 2 s, 86.1 to 83.0% at 3 s): the canvas puts moving vehicles back into the forecast, what it was built for. Standing vehicles gain 1.5 to 2.0 points.
- **Motion (design 7) does not help the moving objects either:** o7 finds what o3c finds, o7b 0.3 to 0.7 points fewer moving vehicles than o6. The aggregate verdict holds where the design aimed.
- **The forecast is the ceiling for moving objects:** at 3 s it misses 83 to 87% of the moving vehicles in every model.

**Entering objects: the token designs' structural gap.** A quarter of the objects at 3 s (21,416 of 89,413; 14,492 at 2 s, 7,271 at 1 s) are not in the 0 s labels. The tokens are detected at 0 s in the grid, so none holds them: the token models find 0.8% of them at 3 s, r1's tube queries 5.0% (standing vehicles that entered: 2.8% against 15.0%). On the objects that are in the 0 s labels, o6 is ahead of r1 in every group (standing vehicles at 3 s 46.4% against 44.5%).

| Where the entering objects were at 0 s (`entering_check.py`) | 40-48 m | 48-56 m | beyond 56 m | not annotated |
|---|---|---|---|---|
| Vehicles at 1 / 2 / 3 s (3,569 / 7,123 / 10,532) | 39.6 / 24.2 / 17.4% | 12.3 / 18.0 / 15.7% | 1.7 / 7.8 / 13.5% | 44.5 / 48.8 / 52.4% |
| All objects at 1 / 2 / 3 s | 32.4 / 20.2 / 14.6% | 6.9 / 12.2 / 10.8% | 0.8 / 4.3 / 8.0% | 58.5 / 62.5 / 66.0% |

- The annotations, and so `boxes.npz`, reach beyond the grid (28% of the annotated boxes lie beyond 40 m, 14.5% between 40 and 56 m); `ObjectTokenHead._targets` keeps only the boxes in the grid at 0 s. Tokens detected out to 56 m could hold 54 / 42 / 33% of the vehicles that enter at 1 / 2 / 3 s; the rest were not annotated at 0 s (no LiDAR or radar point: occluded or far), which no 0 s detection can hold.
- If the token models found the entering objects as often as r1 does, they would find about 900 more objects at 3 s (17.3% to 18.3% of all objects for o6). A candidate design (not built): tokens detected beyond the grid, out to 56 m, trained on the boxes there at 0 s, their masks trained once their objects are in the grid. Its premise is this table; it waits for the user.

### 14 Nov: the user's decisions, the all-data run and design 8

Asked with explicit options on 14 Nov (07:40), the user approved: design 6's all-data run now, design 8 built and tested at 25% against design 6, and the all-data baseline (r1 or the design 3 control) decided only after design 6's all-data result.

**Design 6 on all the data (o6all; `configs/panobench/o6all_object_canvas_pb.py`, `work_dirs/queues/o6all_run.sh`).** Every training sample (load_interval 1), otherwise o6's recipe: from o1b-pb, 6 epochs, GPUs 0 and 2 with one sample each (batch 2, as the 25% runs' one GPU with gradients accumulated over 2 steps), the trunk guard. Smoke test passed (o6's checkpoint through the config reproduces o6's saved output, 0.000% of the voxels differ; the trunk; 8 steps at 14.8 GB). Training since 14 Nov 07:49: 14,065 steps per epoch at 1.65 to 2.0 s, about 40 hours, then `pb_o6all_eval.sh` (pb_o6_eval.sh's decodings and rule). Read against design 6 at 25% (12.37 / 22.34 and 12.24 / 22.10). **Epoch 1 (ended 14:18; the watch's 300 samples, hints only):** VPQ 12.8, PQ_th 14.9 / 13.0 / 12.0 / 10.8, merged mIoU 32.5 / 30.0 / 27.4 / 25.3, IoU 66.7 / 66.2 / 65.4 / 64.6. The trunk guard holds (trunk mIoU 25.8 / 23.6 / 21.6 / 20.2). One all-data epoch has the steps of four 25% epochs; on these samples o6 scored 11.7, 12.9, 13.7, 13.0, 14.0 and 13.8 over its six epochs. Epochs 2 and 3 (15 Nov): 13.4 and 13.1. Training ends about 23:00 on 15 Nov, the evaluation about 02:30 on 16 Nov.

**Design 8: tokens beyond the grid (o8; `configs/panobench/o8_beyond_grid_pb.py`, `ObjectTokenHead(det_range=56, ring_queries=200)`).**
- **Premise** (above, "entering objects"): a quarter of the objects at 3 s are not in the 0 s labels and no token holds them (found 0.8% against r1's 5.0%); 54 / 42 / 33% of the vehicles entering at 1 / 2 / 3 s were annotated 40 to 56 m away at 0 s. The PanoBench box targets hold these boxes (on the training samples, 17% as many boxes with a point between 40 and 56 m as in the grid), with the scene's IDs, so an entering object's box at 0 s and its voxels later share an ID.
- **Design:** the 0 s box targets reach 56 m in x and y (the grid's heights stay); 200 more tokens start uniformly in the ring between the grid and 56 m, with their own start boxes and features, after the grid's 600 (whose start boxes from o1b-pb are kept). A token's masks learn nothing on the grid while its object is outside and the object's voxels once it is inside; its claims, the paint rule and the canvas need no change. test_cfg ring=False decodes without the ring tokens (o6's checkpoint then decodes exactly as o6).
- **Tests** (CPU): the targets out to det_range in x and in y but not in height, an entering object's forecast followed by ID into the grid; the ring's start boxes outside the grid and inside 56 m, on every side in proportion to its area; the ring tokens join the decoder after the grid's in training, their own start features and boxes learn, and ring False gives exactly the head without them; on a toy scene a token for a car parked outside the grid at 0 s learns its masks and claims the car with one ID in each frame after it has entered, and nothing else. **Mutation check:** 13 planted bugs; two survived at first (the range applied in x alone; the ring tokens reading the grid tokens' features), tests were added, all 13 now fail a test.
- **Run** on GPU 1 (another user's, through the watcher, from 14 Nov 08:07): smoke test (o6's checkpoint through the config with ring False reproduces o6's output; the trunk; 8 steps), then o6's recipe, then `pb_o8_eval.sh`. **Reading, fixed before training:** against design 6's two seeds with the trained decoding, a gain if VPQ is above 12.51 or OccSTQ above 22.58 on PanoBench's set (the higher seed plus the spread), same sign on dev and the other scenes, the other metric not below 12.11 / 21.86; a loss by the same sizes downwards; else no difference. The design's own target: entering objects found at 3 s, 0.9% for o6; its premise holds at 2.5% or more, whatever the aggregate does.
- **Epochs 1 and 2 (14 Nov 14:40; the watch's 300 samples, hints only: there o6's two seeds differ by 1.7 VPQ at epoch 2).** VPQ 10.2 and 10.9, against o6's 11.7 and 12.9 and o6-s1's 12.2 and 11.2; PQ_th at 0 s 12.4 and 13.8, against 14.0 and 15.3 and 14.3 and 13.4. So far o8 sits at or below the lower o6 seed. Mean losses over epoch 2, o8 against o6: class 0.261 against 0.182 and box 0.593 against 0.501 (the far boxes are harder; at step 200 the gaps were 0.17 and 0.19, now about half that); mask 0.678 against 0.697 and dice 0.702 against 0.747 (lower because a ring target has no voxels while its object is outside the grid, which makes those masks easy). The trunk guard holds (trunk mIoU at 0 s 25.8). No rule acts on these numbers: the reading above waits for the full evaluation. Training ends about 02:30 on 15 Nov, the evaluation about 06:00.

**Design 8's verdict (15 Nov 06:10; `work_dirs/panobench/o8-pb`): by the reading fixed before training, no difference; what happened is a trade, OccSTQ up and VPQ down, each by more than the seed spread. The premise moves the right way but stays just under its own mark.**

| VPQ / OccSTQ | o8, trained decoding | o8, ring off (chosen on dev) | o8, claims alone | o6 / o6-s1 (trained) | Design 6's mean |
|---|---|---|---|---|---|
| PanoBench's set | 11.92 / **22.61** | 12.04 / 22.05 | 11.66 / 21.85 | 12.37 / 22.34, 12.24 / 22.10 | 12.31 / 22.22 |
| Other scenes | 12.27 / 22.68 | 12.38 / 22.09 | 12.02 / 21.93 | 12.71 / 22.45, 12.60 / 22.21 | 12.66 / 22.33 |
| Dev scenes | 10.79 / 22.17 | 10.94 / 21.73 | | 11.15 / 21.74, 11.01 / 21.54 | 11.08 / 21.64 |

- **The reading, step by step (trained decoding):** OccSTQ 22.61 is above the gain mark 22.58, with the same sign against design 6's mean on dev (+0.53) and on the other scenes (+0.35); but a gain also needs VPQ not below 12.11, and it is 11.92. VPQ 11.92 is below the loss mark 12.11, with the same sign on dev (−0.29) and the other scenes (−0.39); but a loss also needs OccSTQ not above 22.58, and it is 22.61. Neither applies, so the verdict is "no difference". In plain terms: against design 6's mean, +0.39 OccSTQ and −0.39 VPQ on PanoBench's set, both larger than the spread of two seeds (0.24 / 0.13), with the same signs on both splits.
- **Gate:** passes (11.92 / 22.61; chosen decoding 12.04 / 22.05). OccSTQ 22.61 is the highest of any model so far.
- **The premise (entering objects found at 3 s, `o8-pb/entering.md`):** 2.4% against o6's 0.9% and o6-s1's 0.7%, from the table's rounded shares (the rounding bounds it to 2.34 to 2.44%), so just under the 2.5% fixed before training. At 1 s 5.8% against 2.2%. Standing vehicles that entered: 15.7 / 10.4 / 8.2% at 1 / 2 / 3 s against o6's 5.1 / 3.4 / 2.8% (r1 found 15.0% at 3 s). Moving objects that entered stay near zero (0.3% at 3 s), as do pedestrians.
- **Where the VPQ goes:** object PQ at 0 / 1 / 2 / 3 s 15.7 / 12.2 / 10.5 / 9.1 against o6's 16.3 / 12.7 / 10.9 / 9.2; the large vehicles lose (car 31.5 against 32.3 and 32.1, truck 22.6 against 23.7 and 23.0, bus 25.2 against 26.4 and 26.7, trailer 8.9 against 10.0), the small classes do not move. AP at 1 to 3 s is higher (40.5 / 31.6 / 25.3 against 40.4 / 31.1 / 24.5) and OccAQ too (22.5 / 18.7 / 15.7 against 22.2 / 18.3 / 15.2): the ring tokens add later objects with IDs that follow them, which OccSTQ rewards, while the grid's vehicles are segmented a little worse. With the ring tokens dropped at test time (ring off) VPQ stays below design 6 (12.04) and OccSTQ falls back into its range (22.05), so most of the VPQ loss (0.27 of 0.39) comes from training with the wider range, and 0.12 from the ring tokens' output.
- **Other metrics (trained decoding):** forecast mIoU / IoU over 1 to 3 s 28.99 / 65.29 (o6 29.04 / 65.26); RayPQ at 1 / 2 / 4 m 12.64 / 17.61 / 21.27 (o6 12.93 / 18.08 / 21.69); ID switches 172 (o6 135, o6-s1 142).
- **Not tried, and not planned without the user:** a variant that keeps the targets beyond the grid for the ring tokens only, so the grid tokens train as in design 6. (Started the same day, below.)

**Design 6 on all the data, the result (16 Nov 02:30; `work_dirs/panobench/o6all-pb`): all the data lifts design 6 by +0.82 VPQ and +0.71 OccSTQ, to 13.13 / 22.93 on PanoBench's set, the best of any model; +1.8 / +1.7 above r1's recipe on all the data.**

| VPQ / OccSTQ | o6all, trained decoding | o6all, the paint rule at 0.3 (chosen on dev) | o6all, claims alone | Design 6 at 25%, mean of two seeds | r1's refiner on all the data (`s2-refiner-pb`, 5 Nov) |
|---|---|---|---|---|---|
| PanoBench's set | **13.13 / 22.93** | 13.08 / 23.19 | 13.03 / 22.30 | 12.31 / 22.22 | 11.3 / 21.2 |
| Other scenes | 13.48 / 23.06 | 13.43 / 23.32 | 13.35 / 22.40 | 12.66 / 22.33 | |
| Dev scenes | 12.14 / 22.30 | 12.08 / 22.54 | 12.06 / 21.75 | 11.08 / 21.64 | |

- **Against design 6 at 25% (the reading):** +0.82 VPQ and +0.71 OccSTQ on PanoBench's set with the trained decoding, +0.83 / +0.73 on the other scenes, +1.06 / +0.66 on dev: about six times the seed spread in VPQ and three times in OccSTQ. All the data added r1 only +0.4 / +0.3 (5 Nov), so the token design uses data better than the refiner alone.
- **Against the previous best model on all the data** (r1's refiner continued on all the data, 11.3 / 21.2): +1.8 VPQ, +1.7 OccSTQ.
- **Other metrics (trained decoding):** forecast mIoU / IoU over 1 to 3 s 29.82 / 66.06 (o6 29.04 / 65.26; r1 on all the data 28.23 / 65.31; PanoBench's SparseWorld-TC 22.8 / 47.6); RayPQ at 1 / 2 / 4 m 13.41 / 18.66 / 22.20 (o6 12.93 / 18.08 / 21.69; SparseOcc 11.2 / 16.5 / 20.1); ID switches 175. The chosen decoding: RayPQ 13.37 / 18.65 / 22.24, forecast 29.70 / 66.00.
- **Decoding chosen on dev:** the paint rule at 0.3 (smaller margin over r1 +2.52 against the trained one's +2.42); stage off 11.66 / 21.52 on dev, so the canvas stage adds +0.48 / +0.78 there.
- **Watch's 300 samples per epoch:** VPQ 12.8 / 13.4 / 13.1 / 13.6 / 14.6 / 14.7 (o6 at 25%: 11.7 to 14.0).
- **The all-data baseline:** asked on 14 Nov as "r1 or the design 3 control". r1's recipe on all the data already exists (`s2-refiner-pb`, above), so that comparison needs no run. What stays open for the user is whether to also train design 3's control on all the data, which would isolate the canvas's gain at that scale (at 25%: +0.43 / +0.72 over two seeds each); about 40 h on two GPUs.

**Design 8's seed repeat (16 Nov 10:15; `work_dirs/panobench/o8-s1-pb`): the trade holds over two seeds, by the reading fixed in `pb_o8_seed.sh`.**

| VPQ / OccSTQ, trained decoding | o8 (seed 0) | o8-s1 (seed 1) | Design 8's mean | Design 6's mean | Difference |
|---|---|---|---|---|---|
| PanoBench's set | 11.92 / 22.61 | 12.05 / 22.38 | 11.99 / 22.50 | 12.31 / 22.22 | −0.32 / +0.28 |
| Other scenes | 12.27 / 22.68 | 12.40 / 22.51 | 12.34 / 22.60 | 12.66 / 22.33 | −0.32 / +0.27 |
| Dev scenes | 10.79 / 22.17 | 10.79 / 21.72 | 10.79 / 21.95 | 11.08 / 21.64 | −0.29 / +0.31 |

- **Reading:** design 8's seed spread is 0.13 VPQ and 0.23 OccSTQ (design 6's 0.13 / 0.24). On PanoBench's set its mean VPQ is 0.32 below design 6's (more than 0.13) and its mean OccSTQ 0.28 above (more than 0.24, narrowly), with the same signs on dev and on the other scenes: by the rule, the trade is a result. Design 8 trades about a third of a point of VPQ for about a quarter of a point of OccSTQ.
- **o8-s1's other decodings:** ring off 12.07 / 21.86, claims alone 11.80 / 21.69; forecast mIoU / IoU 29.02 / 65.30, RayPQ 12.56 / 17.83 / 21.50, ID switches 142.
- **Entering objects found** (`o8-s1-pb/entering.md`, counts weighted from the table's shares): at 1 / 2 / 3 s o8-s1 5.50 / 3.66 / 2.38%, o8 5.80 / 3.69 / 2.39%, o6 2.22 / 1.29 / 0.86%, o6-s1 2.11 / 1.24 / 0.71%. Both seeds of design 8 find about three times as many, and both stay just under the 2.5% mark at 3 s. Standing vehicles that entered, at 3 s: 8.5% and 8.2% against 2.8% and 2.7%.
- GPU 1 went straight on to o3c-s2 (10:13).

**16 Nov 04:30, the user's decision (asked with explicit options):** train design 3's control on all the data too (o3call; `configs/panobench/o3call_design3_control_pb.py`, `work_dirs/queues/o3call_run.sh`, `pb_o3call_eval.sh`), the baseline that isolates the canvas at full scale. Its built config differs from o6all's in the canvas stage alone, the same difference as between o3c and o6. Order: when o8b's evaluation frees GPU 2 (about 20:30 on 16 Nov), the smoke test there (o3c's checkpoint reproduces its saved output; the trunk; 8 steps), then RayPQ over the four horizons of o6all's output as a filler; the training on GPUs 0 and 2 when o6-s2's evaluation frees GPU 0 (about 00:30 on 17 Nov), about 40 h, then the evaluation on GPU 0 (about 20:00 on 18 Nov). **Reading, fixed before it trains:** the canvas's gain at full scale is o6all minus o3call with the trained decoding; it counts if above 0.23 VPQ or 0.24 OccSTQ (the largest seed spreads on any split) on PanoBench's set with the same sign on dev and on the other scenes; read beside the gain at 25% (+0.43 / +0.72).

### 15 Nov: no GPU stays free (the user's instruction)

The user, 15 Nov: "Don't keep any of the GPUs free." GPU 1 had been idle since o8's evaluation ended at 06:06. The all-data baseline still waits for the user's choice after o6all's result, so the GPUs take 25% runs of approved designs meanwhile; the approved baseline takes the next GPU that frees.

| GPU | Run | Starts | Read for (fixed in its script before it trains) |
|---|---|---|---|
| 1 (through the watcher) | **o8-s1**: design 8 with seed 1 (`work_dirs/queues/pb_o8_seed.sh 1`, `gpu1/91_o8_s1.sh`) | 15 Nov 11:44; smoke test passed (trunk 0.000%, 8 steps, 15.3 GB) | Whether design 8's trade holds over two seeds: its mean OccSTQ above design 6's mean (22.22) and its mean VPQ below it (12.31), each by more than the larger seed spread of the two designs, on PanoBench's set, with the same signs on dev and the other scenes; the entering objects at 3 s for both seeds of both designs |
| 2 (when o6all's training ends, about 23:00) | **o8b**: design 8 with the matching split (`configs/panobench/o8b_beyond_grid_split_pb.py`, `o8b_run.sh`, `pb_o8b_eval.sh`) | waits for 17 GB free on GPU 2 | 1. o8's reading against design 6's two seeds, unchanged. 2. Against o8: the split recovers the VPQ if o8b is above o8's 11.92 by more than 0.13, same sign on both splits, with OccSTQ not below o8's 22.61 by more than 0.24. 3. Entering objects at 3 s at least 2.5% |
| 0 (when o6all's evaluation ends, about 02:30 on 16 Nov) | **o6-s2**: design 6 with seed 2 (`pb_o6_seed.sh 2`, `after_o6all_gpu0.sh`) | waits for `pb_o6all_eval.done` | A third seed of the best model: design 6's mean and spread over three trainings, for the thesis's main table |

**Design 8b, the split matching (`ObjectTokenHead(ring_split=True)`).** o8 matched every token to every target, and 0.27 of its 0.39 VPQ loss stayed with the ring tokens left out at test time, so the grid's tokens trained worse. With the split, two assignments per sample: the grid's 600 tokens match only the targets whose 0 s centre lies in the grid's x and y range (from the lower edge up to, not at, the upper one, as `_targets` bounds it), the ring's 200 only the others; a target beyond the ring tokens' number stays unmatched. Without the ring tokens (test time, ring false) nothing changes. The grid's tokens then train on design 6's targets.
- **Tests (`tests/test_object_token_head.py`, 4 new; the head, canvas, refiner and config files: 118 passed, 16 skipped):** hand-built scenes with equal class logits, so a match's cost is the centres' L1 distance: the last grid token on a target beyond the grid and the first ring token on one inside swap partners when split; the grid's bounds in x and in y, at the lower edge (in) and the upper edge (out); more targets beyond the grid than ring tokens leave the extra one unmatched, even with a grid token on it; through `loss()`, the split pairs give the hand-computed box loss 0.5 and the unsplit 0.
- **Mutation check** (on a scratch copy, so no running job could import a broken file): 10 planted bugs (inside and outside swapped, either edge on the wrong side, x alone, the ring starting one token early, the split never applied, applied without ring tokens or to unsplit heads, the ring taking the grid's targets too, target indices not mapped back); all 10 fail a test.
- **Config check:** o8b's built config differs from o8's in `ring_split=True` alone.
- **Started 15 Nov 23:10 on GPU 2** (o6all's training ended there): the smoke test passed (o6's checkpoint through o8b's config with ring false reproduces o6's output, 0.000%; the trunk 0.000%; 8 steps, the ring's start boxes and features get gradients, 15.3 GB). 7,033 steps per epoch, training to about 17:00 on 16 Nov, the evaluation to about 20:30. First steps against o8 (100 / 200 / 300): class loss 0.315 / 0.295 / 0.305 against 0.296 / 0.283 / 0.283, box 0.82 / 0.74 / 0.82 against 0.65 / 0.63 / 0.68, mask 1.36 / 1.33 / 1.49 against 0.84 / 1.03 / 0.79: higher. A likely reason, not checked: the beyond-grid targets now go to the new ring tokens alone, whose features start untrained, where o8 could give them to the grid's tokens. Read again after epoch 1.

**Queue on 16 Nov 02:45.** GPU 0: o6-s2 started at 02:31 when o6all's evaluation ended (smoke test passed: trunk 0.000%, 8 steps). GPU 1: after o8-s1 (evaluation to about 09:30), the watcher starts o3c-s2, design 3's control with a third seed (`pb_o3c_seed_any.sh 2`, `gpu1/92_o3c_s2.sh`; pb_o3c_seed.sh with GPU 1 allowed), so both designs get three trainings for the main table. GPU 2: o8b to about 20:30.

### 16 Nov: a DBSCAN baseline on SparseWorld-TC's forecast (the user's request)

**Request (16 Nov):** "As a new baseline, apply DBSCAN on the output of SparseWorld-TC, and report back VPQ, and the other metrics."
- **Input:** the released SparseWorld-TC's own semantic forecast on PanoBench (their checkpoint through our code, `work_dirs/panobench/s2-mln-pbtrunk/preds_trunk`, all 6,019 val samples; forecast mIoU / IoU 22.73 / 47.43 over 1-3 s).
- **Method (`tools/panoptic/baselines.py b7`):** per frame, DBSCAN (scikit-learn) on each thing class's voxel centres in metres (`--eps`, `--min-samples` with the voxel itself); DBSCAN's noise voxels keep their class without an ID; IDs carried from frame to frame by B2's greedy IoU under ego motion; score = cluster size. eps 0.7 m with min_samples 1 is B2 (connected components, 26-neighbourhood) exactly. Stuff voxels keep their class.
- **Tests (`tools/panoptic/test_baselines.py`, 4 new, 21 pass):** eps in metres joins two pieces of a car 0.8 m apart at 0.9 m and not at 0.7 m, and never joins a touching pedestrian; min_samples leaves a stray voxel (from 2) and a 2 x 2 block (from 5) without an ID, in a class clustered after another; on a random grid DBSCAN at 0.7 m groups exactly as scipy's 26-neighbourhood components and at 0.5 m as the 6-neighbourhood; through the frame linking, one ID for a car cut in two at 0 s with eps 0.9 m, two with 0.7 m and the whole car taking the first piece's. **Mutation check:** 10 planted bugs; one survived at first (noise voxels given an ID, hidden because noise came only from the first class clustered), the test was extended; all 10 now fail.
- **Rule, fixed in `work_dirs/queues/dbscan_baseline.sh` before any output:** the settings are chosen on the dev scenes only, among eps 0.5 / 0.7 / 1.0 / 1.5 / 2.0 m and min_samples 1 / 4 / 8, by the largest smaller margin over r1 on dev, min(VPQ − 9.56, OccSTQ − 19.88); the chosen setting and B2's are then saved on all val and scored on PanoBench's set and the other scenes, with PanoBench's forecast metric; RayPQ at 0 s on GPU 2 when o8b's evaluation frees it (`dbscan_raypq.sh`).
- **Run:** CPU, 12 workers, from 16 Nov 09:10; about 0.75 s per sample and setting (60 dev samples: VPQ 2.1 / OccSTQ 10.0 at 0.7 m and min_samples 1, a first look only).

**Result (16 Nov 10:30; `work_dirs/panobench/dbscan-trunk`): DBSCAN on SparseWorld-TC's forecast reaches VPQ 5.96 / OccSTQ 12.92 on PanoBench's set, the lowest of the methods; +1.09 / +0.21 above the connected components (B2).**
- **The choice on dev** (`dev/choice.log`): eps 0.7 m with min_samples 8 (a voxel joins an object only with at least 8 voxels of its class in its 3 x 3 x 3 neighbourhood, itself included); dev 5.41 / 12.43. Every setting is far below r1 (smaller margins −7.45 to −8.29). Larger eps lowers OccSTQ (1.5 m 12.01, 2.0 m 11.59: neighbouring objects merge); eps 0.5 m with min_samples 8 finds nothing, since within 0.5 m a voxel has at most 7 voxels counting itself.

| VPQ / OccSTQ (OccAQ, OccSQ) | PanoBench's set | Other scenes | Dev scenes | ID switches |
|---|---|---|---|---|
| DBSCAN, eps 0.7 m, min_samples 8 (chosen) | **5.96 / 12.92** (6.98, 23.92) | 6.14 / 13.02 | 5.41 / 12.43 | 1,317 |
| B2: connected components (eps 0.7 m, min_samples 1) | 4.87 / 12.71 (6.75, 23.92) | 5.01 / 12.82 | 4.40 / 12.17 | 1,282 |

- **Per horizon (chosen, PanoBench's set), PQ / object PQ / stuff PQ / AP / OccAQ:** 0 s 12.6 / 8.6 / 19.2 / 24.4 / 13.9; 1 s 10.7 / 6.1 / 18.4 / 18.1 / 10.4; 2 s 9.6 / 5.1 / 17.1 / 13.7 / 8.5; 3 s 8.3 / 4.1 / 15.2 / 11.6 / 7.1. VPQ = SQ 54.9 × RQ 9.2 (B2: 55.1 × 7.5).
- **VPQ per class (chosen; B2 in brackets):** bus 19.8 (15.8), truck 17.1 (14.1), car 15.2 (13.1), construction vehicle 4.2 (3.3), trailer 2.5 (1.7), motorcycle 0.5, barrier 0.4, pedestrian, bicycle and traffic cone 0.0.
- **Forecast mIoU / IoU over 1 to 3 s:** 22.73 / 47.43 for both, the trunk's own (DBSCAN changes no class).
- **In context (PanoBench's set):** the main model's tube head on the same forecast 7.5 / 16.2; r1 10.91 / 20.89; design 6 12.37 / 22.34, on all the data 13.13 / 22.93; a perfect head on this forecast (ub, oracle) 19.4 / 20.3. The gap to the trained models is mostly association: OccAQ 7.0 against design 6's 16.4.
- **RayPQ at 0 s:** on GPU 2 when o8b's evaluation ends (`dbscan_raypq.sh`).

**DBSCAN's RayPQ at 0 s (17 Nov; `dbscan-trunk/raypq_*.log`, all 6,019 val samples):** the chosen setting (eps 0.7 m, min_samples 8) 7.52 / 13.25 / 18.01 at 1 / 2 / 4 m (objects 9.22, stuff 19.98 at 2 m); B2 7.45 / 13.06 / 17.73. For reference r1 11.60 / 16.46 / 20.09, the tube head on the same forecast 8.0 / 13.9 / 18.7, SparseOcc 11.2 / 16.5 / 20.1.

### 16-17 Nov: the NFS copy hang

From the evening of 16 Nov, `cp` (and `cat`) from and to `/home` (NFS 4.2) blocked for hours inside the server-side copy (`handle_async_copy`), while plain reads and writes went through. Three evaluations stopped at their `cp -n` of the dev predictions: o8b and o6-s2 (found and freed 17 Nov 04:40) and o3c-s2 (stuck from 17 Nov 04:41, found 18 Nov 08:20: **GPU 1 stood idle for 27 hours**, since the watcher starts no job while one runs). Each was freed by hand: the script paused (SIGSTOP), the stuck `cp` killed, the files copied with plain reads and writes (`work_dirs/queues/copy_missing.py`), the copies that pre-existed checked byte for byte (all equal), the script resumed. A guard that would do this unattended was refused by the permission system (it kills processes); instead every new script copies with `copy_missing.py`, and running ones are checked by hand.

### Design 8b and design 6's third seed (17 Nov)

| VPQ / OccSTQ, trained decoding | PanoBench's set | Other scenes | Dev scenes | Forecast mIoU / IoU | RayPQ @1/2/4 m |
|---|---|---|---|---|---|
| o8b (design 8 with the matching split) | 12.07 / 22.66 | 12.45 / 22.79 | 10.79 / 22.03 | 29.04 / 65.24 | 12.65 / 17.69 / 21.32 |
| o8b, ring off (chosen on dev) | 12.14 / 21.87 | 12.52 / 21.97 | 10.86 / 21.32 | 28.90 / 65.21 | 12.57 / 17.63 / 21.43 |
| o8 / o8-s1 (design 8) | 11.92 / 22.61, 12.05 / 22.38 | 12.27 / 22.68, 12.40 / 22.51 | 10.79 / 22.17, 10.79 / 21.72 | | |
| o6-s2 (design 6, seed 2) | 12.31 / 22.28 | 12.67 / 22.43 | 11.02 / 21.55 | 28.98 / 65.29 | 12.59 / 17.77 / 21.39 |

- **Design 6 over three seeds:** 12.37 / 22.34, 12.24 / 22.10, 12.31 / 22.28: mean 12.31 / 22.24, spread 0.13 VPQ and 0.24 OccSTQ (standard deviation 0.07 / 0.12).
- **o8b by its reading (`pb_o8b_eval.sh`):** 1. against design 6, "no difference" by the letter, as o8: OccSTQ 22.66 is above the gain mark 22.58 with the same sign on both splits, but VPQ 12.07 is below 12.11; VPQ is below the loss mark with the same signs, but OccSTQ is above 22.58. 2. against o8 (11.92 / 22.61): +0.15 VPQ (more than 0.13), +0.18 on the other scenes, +0.006 on dev (10.7906 against 10.7850: positive, but nil), OccSTQ +0.05: met by the letter. The reading was fixed before o8-s1 existed; against design 8's mean over two seeds (11.99 / 22.50) the split is +0.08 / +0.16, within design 8's own seed spread (0.13 / 0.23), so the split's effect is not shown. 3. entering objects found at 3 s: **2.59%** (o8 2.39%, o6 0.86%): the premise's 2.5% is reached (the table's rounding bounds it to 2.54 to 2.64%). Standing vehicles that entered: 9.2% at 3 s (o8 8.2%, o6 2.8%).
- o8b's seed repeat (o8b-s1, `pb_o8b_seed.sh 1`, its reading fixed in the script) trains on GPU 1 since 18 Nov 08:24.

### 18 Nov: the supervisor's notes

The user passed on four notes from the supervisor:
1. OPUSv2: voxel refinement. Check if there's a parallel between what the paper OPUSv2 does and what we do, and whether it can be used.
2. Check if we can use more queries: 600 tokens per timestamp, and whether the queries retain their order, i.e. whether query 0 follows a specific region across the 4 timestamps.
3. Supervise the add-ons within the SparseWorld-TC loop: instead of working on the trunk's end result, train the models within the internal iterations that refine the anchors, for the different architectures we implement.
4. Compare computation times with SparseWorld-TC alone.

**Note 1, OPUS-V2** (arXiv 2608.29187, 29 Aug 2026, "OPUS-V2: Bridging the Gap between Sparse Points and Dense Voxels", Wang et al.; the code README calls it "Continuous Prediction Discretization"). OPUS is the sparse point-set occupancy predictor SparseWorld-TC builds on (learned queries, a coarse-to-fine number of points per query, Chamfer losses). OPUS-V2 adds a point-voxel transformation (PVT) after the decoder: each point's latent feature and its offsets from its query's centre and from its voxel's centre go through two VFE layers (a per-point MLP, max-pooled per voxel) and two 3D sparse convolutions (the first spreads into empty voxels), which predict each voxel's class with free as a class, under a class-weighted focal loss. **The PVT runs after every decoder stage and is supervised at every stage** (their Eq. 7 sums the Chamfer and voxel losses over the 5 stages). It replaces OPUS's nearest-neighbour class proxy and adds +3.4 RayIoU (Table 5; 44.0 RayIoU for the large model on Occ3D). The offsets add +0.8 RayIoU over the latent feature alone (Table 6). The authors plan to replace the sparse convolutions by 2D ones "as in FlashOcc" for deployment.
- **The parallel:** our voxel refiner (r1, in every design since) is the same idea on SparseWorld-TC's points, reached independently on 27 Oct: the trunk's points (their class probabilities, count and anchor feature per voxel) turned into a voxel grid by a learned network that also fills empty voxels and gives each voxel a class with free; it too replaced the trunk's own decoding (forecast mIoU over 1 to 3 s 22.7 to 27.7 at 25%). Ours is already the 2D (FlashOcc) form their future work names. The differences: they supervise it after every stage, we after the last only; they read per-point latent features and offsets, we class probabilities, a count and the anchor's feature; theirs is 3D sparse, ours a 2D U-Net with the heights in channels.
- **What we take:** the supervision after every stage, as design 9r below (it is also note 3 for the refiner). Per-point offsets as refiner inputs are a later option (SparseWorld-TC's points carry no latent feature of their own).

**Note 2, do the anchors keep their order?** Every forecast frame starts from the same 600 learned anchors (start points and features), plus the frame's time embedding and the plan's MLN; the temporal attention is full attention over all frames' anchors, so nothing ties anchor q of one frame to anchor q of another. October's WP5 assumed it (a tube = one anchor index over the 4 frames, ID = index) without measuring it. Measured now (`tools/panoptic/analysis/anchor_order.py`, 6 hand-computed tests, 8 planted bugs all caught): the released trunk's final-layer anchors on the 1,206 dev samples, per pair of consecutive frames, how far each anchor's centroid moves in the world and in its own ego frame, whether its nearest anchor in the previous frame is itself, and whether the object most of its points lie on is the same object one frame later.

| Released trunk, dev scenes (1,026 samples with four frames, 600 anchors, last layer) | 0 -> 1 s | 1 -> 2 s | 2 -> 3 s |
|---|---|---|---|
| An anchor's centroid moves, in the world (median / 90th percentile) | 6.09 / 10.13 m | 6.17 / 10.10 m | 6.23 / 10.14 m |
| ... in its own frame's ego frame | 0.89 / 3.50 m | 0.82 / 3.42 m | 0.78 / 3.34 m |
| Its nearest anchor of the previous frame is itself | 23.2% | 23.5% | 23.4% |
| Anchors with at least half of their points on one object | 3.0% | 2.5% | 2.2% |
| ... still on that same object one frame later | 28.7% | 30.7% | 30.6% |
| ... their object still held by some anchor (any index) | 85.7% | 86.4% | 84.9% |

- **The anchors keep their place around the car, not in the world:** in its own ego frame an anchor moves a median 0.8-0.9 m from one forecast frame to the next, in the world 6.1 m, the ego's own motion over a second. So anchor q is a fixed region around the car, and the world moves through it.
- **So the order does not carry objects:** an anchor on an object is on the same object one second later 29-31% of the time, while 85-86% of those objects are still held by some anchor with another index. An object's identity over time therefore needs matching or a token that is one object in every frame (design 3's tokens). This also explains part of WP5's weak result (October: a tube = one anchor index over the 4 frames).
- **Using 600 tokens per timestamp:** the trunk already has 600 per timestamp; as they do not follow objects, more per-timestamp tokens would need association across time. Our object tokens are one token per object over all frames by construction (600 of them, plus 200 beyond the grid in design 8).
- Few anchors lie mostly on one object (2-3%): with 128 points spread over a region, an anchor mostly mixes an object with what surrounds it.

**Note 3, the add-ons inside the loop.** The trunk's decoder is a loop of 6 layers that refine the anchors' points (1, 4, 16, 32, 64, 128 points per anchor, OPUS's coarse-to-fine scheme) and return every layer's points, class scores and anchor features; all our add-ons read the last layer only. One earlier attempt: "Mask2Former inside the trunk" (19-20 Oct, our own labels), instance tokens stepping after every trunk layer with gated feedback into the anchors, VPQ 5.3 against 5.6 for the head after the trunk; the gates never opened.
- **Design 9r, the refiner in the loop (built 18 Nov):** `VoxelRefiner(loop_layers=(2, 3, 4), loop_weight=1/3)`: in training the refiner (shared weights) also reads layers 2, 3 and 4 (16, 32, 64 points per anchor) and adds its occupancy and class losses there, the three together weighing as the last layer's, with the gradient into each layer's anchor features as at the last; the extra passes are recomputed in the backward pass (gradient checkpointing) so the training stays under 19 GB; inference is design 6's. On design 6 (o6): `configs/panobench/o9r_refiner_in_loop_pb.py`, which differs from o6's in these two settings only. **Tests** (`tests/test_voxel_refiner.py`, 6 new, 26 pass): the loop losses with a zeroed head equal ln 2 and ln 17 times the loop weight per layer; each loop layer reads its own points, scores and features (equal to an independent construction, and the layers differ); the gradient reaches layers 2-4's anchor features only as trunk_grad_inputs allows, never the points; inference does not change whatever the earlier layers hold; the detector adds the loop losses after the refiner's own; checkpointing gives the same losses and gradients. **Mutation check:** 12 planted bugs, all caught. **Run:** GPU 2 after o3call's training and the timing window (`work_dirs/queues/after_o3call_gpu2.sh`, `o9r_run.sh`, `pb_o9r_eval.sh`). **Reading, fixed before training** (in `pb_o9r_eval.sh`): against design 6's three seeds, a gain if VPQ is above 12.50 or OccSTQ above 22.58 with the same sign against design 6's mean on dev and on the other scenes and the other metric not below 12.11 / 21.86; a loss by the same sizes downwards; else no difference; beside it the forecast mIoU / IoU over 1 to 3 s (design 6: 29.04, 28.93, 28.98 / 65.26, 65.13, 65.29). An honest expectation: the trunk trains at 1% of the learning rate (2e-6), so in 6 epochs at 25% the loop's gradient moves the trunk little; most of the effect will be on the shared refiner.
- **Design 9t, the tokens in lockstep with the loop (built 18 Nov):** `ObjectTokenHead(anchor_loop=True, anchor_grad=1.0)`: token layer l reads the anchors of the trunk's layer round((l + 1) L / T) - 1 (layer l, both loops having 6 layers; today every token layer reads the last), and the tokens' losses reach those layers' anchor features (the points get none), so every iteration of the loop is trained by the object task. On design 6: `configs/panobench/o9t_tokens_in_loop_pb.py` (differs from o6's in these two settings). **Tests** (`tests/test_object_token_head.py`, 4 new, 44 pass): the layer mapping (6 on 6, 2 on 6 -> 2 and 5, 3 on 6 -> 1, 3, 5); each token layer's keys and values equal a computation by hand from its trunk layer's frame-0 anchors, and without anchor_loop the last layer's; the decoder feeds token layer l its own pair; gradient into the read layers' features only, frame 0 only, never the points, and at anchor_grad 0.5 exactly half that at 1. **Mutation check:** 10 planted bugs, all caught. **Run:** GPU 0 after o3call's evaluation (about 21:00, `after_o3call_gpu0.sh`, `o9t_run.sh`, `pb_o9t_eval.sh`; its smoke test has two checks, since o6's checkpoint cannot reproduce o6 when the tokens read other anchors). **Reading, fixed before training:** as design 9r's, against design 6's three seeds; beside it the objects' PQ per horizon and the ID switches.
- **Not built yet:** a feedback form (the next trunk layer reads the refined forecast or the tokens), which October's attempt (gates that never opened) suggests needs care; and the canvas inside the loop, which needs the feedback form.
- **Queue on 18 Nov 09:25:** GPU 2 after o3call's training (about 17:30): the timing window, then o9r. GPU 0 after o3call's evaluation (about 21:00): o9t. GPU 1: o8b-s1 (training to about 03:00 on 19 Nov), o3c-s2's RayPQ, then the blind-stage control's seed 1 (`gpu1/93_o6c_s1.sh`, through the watcher).
- **18 Nov 18:15:** o9r passed its smoke test (o6's checkpoint reproduces o6's saved output exactly; the trunk's forecast as saved; 8 steps, peak 14.8 GB; the loop losses at a third of the last layer's each) and trains on GPU 2. GPU 0: o3call's evaluation, then the timing re-run, then o9t.

**Note 4, computation time:** `tools/panoptic/time_models.py` times each model per sample (batch 1, scene order, after warm-up) and, in the same run, the trunk's three parts (images, anchor decoder, the trunk's own decoding) and our added parts (refiner, canvas stage, token decoder, the instance head's decoding), with peak memory and parameter counts. It needs the GPU to itself: it runs on GPU 2 when o3call's training ends (about 17:30, `gpu2_window.sh`) for the trunk with its tube head, r1, design 3 (o3c), design 6 (o6) and design 8 (o8). A two-sample functional test on a shared GPU worked (numbers not reported: shared GPU).
- **The 18:00 run on GPU 2 (GPU to itself; 60 dev samples after 10 warm-up, from the start of scene-0268; TITAN RTX) timed three of the five models:**

| Inference per sample | Total | SparseWorld-TC's parts (images + anchor decoder + its own decoding) | Added | Peak GPU memory | Parameters added (trunk 79.4 M) |
|---|---|---|---|---|---|
| Trunk with its tube head (s2-mln-pb) | 224 ms (sd 17) | 159 ms (28 + 96 + 34) | 66 ms (instance head 62, of which token decoder 22) | 3.47 GB | 10.35 M |
| r1, the voxel refiner | 372 ms (sd 19) | 159 ms | 213 ms (refiner 66, instance head 86) | 5.52 GB* | 14.41 M |
| Design 3 control (o3c) | 722 ms (sd 45) | 160 ms | 563 ms (refiner 66, instance head 297, of which token decoder 38) | 7.81 GB* | 61.63 M |

  \* may hold the earlier models' memory (below). The trunk's three parts are the same in all three (159-160 ms), so SparseWorld-TC alone costs about 160 ms per sample here. Of the timed added parts the instance head's predict is the largest, and within it the work after its token network (o3c: 297 ms, of which the token decoder 38 ms); the rest of the added time lies outside the parts timed (r1 about 60 ms, o3c about 200 ms).
- **The run was killed** at about 18:05 while it loaded design 6 (exit 137, SIGKILL; our memory cgroup counts one more out-of-memory kill in this session's scope): the host's 187 GB and its 7.6 GB of swap ran out. It was the largest process: every process of ours holds about 10-11 GB (the nuScenes tables), o3call's evaluation had just started three such processes, o8b-s1 trains with four loader workers, and the tool held all 70 samples at once. No other job was hit (all running on 18:10).
- **A fault found in the tool:** a wrapper keeps its model's bound method and the model keeps the wrapper, so `del model` did not free a model (a reference cycle) and the next model's peak memory could hold it. Fixed: the wrappers are taken off and the model freed (garbage-collected) before the next one, and the run prints what was left on the GPU before each model; it also loads one sample at a time, and with `--gpu-index` looks at the GPU's processes after every sample and reports any other. **Tests** (`tools/panoptic/test_time_models.py`, 8, on a hand-run clock): nested calls and synchronisation (earlier GPU work not counted, the call's own queued work counted), unwrap restores the methods and frees the object without the garbage collector (and without unwrap it outlives `del`), the means by hand (a part a sample did not run counts 0 ms), the PID list. **Mutation check:** 10 planted bugs, all caught. Functional run on GPU 0 beside o3call's evaluation (times not reported): 0.01 GB left before the second model, and the three evaluation processes reported.
- **Re-run:** all five models in one run on GPU 0 between o3call's evaluation and design 9t (`work_dirs/queues/after_o3call_gpu0_v2.sh` runs `gpu0_window.sh`, then `o9t_run.sh o9t 0`; it replaces `after_o3call_gpu0.sh`), about 15 minutes, with the timing process first in line for the kernel should memory run out again (oom_score_adj 500), so that no training run is lost for it. Designs 9r (inference as design 6) and 9t are timed once trained.
- **The re-run (18 Nov 20:40-20:55, `work_dirs/panobench/timing/timing_gpu0.json`; GPU 0, nothing else on it after any sample of any model; 0.00-0.01 GB left on the GPU before each model; 60 dev samples after 10 warm-up from the start of scene-0268, batch 1, TITAN RTX) gives the comparison:**

| Inference per sample | Total (sd) | Times SparseWorld-TC's own parts | SparseWorld-TC's parts (images + anchor decoder + its decoding) | Added | Of the added: refiner / canvas stage / instance step (token network) | Peak GPU memory | Parameters added (trunk 79.4 M) |
|---|---|---|---|---|---|---|---|
| Trunk with its tube head (s2-mln-pb) | 223 ms (7) | 1.4 | 161 ms (29 + 98 + 34) | 62 ms | - / - / 58 (21) | 3.47 GB | 10.35 M |
| r1, the voxel refiner | 381 ms (20) | 2.4 | 161 ms | 220 ms | 67 / - / 86 (21) | 3.89 GB | 14.41 M |
| Design 3 control (o3c) | 585 ms (50) | 3.6 | 162 ms | 423 ms | 67 / - / 296 (38) | 4.54 GB | 61.63 M |
| Design 6 (o6) | 657 ms (44) | 4.1 | 162 ms (29 + 98 + 35) | 495 ms | 67 / 38 / 291 (38 + 38 for the canvas, below) | 4.54 GB | 62.72 M |
| Design 8 (o8) | 682 ms (41) | 4.2 | 162 ms | 520 ms | 67 / 40 / 306 (47 + 47) | 4.60 GB | 62.78 M |

  - **SparseWorld-TC alone costs 161-162 ms per sample** (6.2 samples per second): its images 29 ms, its anchor decoder 98 ms, its own decoding into occupancy 34 ms, the same inside every model. Design 6, the best model, takes 4.1 times that, 657 ms (1.5 samples per second), with 1.1 GB more peak memory than the trunk with its tube head (4.54 against 3.47 GB).
  - **Where the added time goes, design 6:** the refiner 67 ms, the canvas stage 38 ms, the token network 38 ms (run twice, below), the instance step after the token network (claims, the paint rule, the IDs on the voxels, the outputs) about 250 ms, and about 60 ms outside the parts timed (r1, design 3 and the tube head have 4-67 ms there). The instance step after the network is the largest single part in designs 3, 6 and 8 (253-260 ms), larger than SparseWorld-TC itself.
  - **Designs 6 and 8 run the token network twice per sample at test time:** once for the canvas (`refined_for` calls `token_boxes`, which decodes) and once in `predict`; in training the decoding is kept in `outs['obj_decoded']` and used once. Keeping it at test time too would save about 38 ms (design 6) and 47 ms (design 8) per sample without changing any output. Not changed: every score so far came from the code as it is. (Changed on 22 Nov with the user's approval; the outputs change only within the model's run-to-run variation on the GPU. Timed in one window: design 6 652 -> 609 ms, design 8 688 -> 631 ms; see "22 Nov 14:15".)
  - **The 18:00 run agrees on the trunk and r1** (224 against 223 ms, 372 against 381) **but had design 3 at 722 ms**: the difference, 137 ms, lies wholly outside the parts timed (instance step 297 against 296, refiner 66 against 67), and that model was timed in the minutes before the host ran out of memory. Its peaks (5.52 and 7.81 GB) held the earlier models (3.89 and 4.54 GB now). The re-run replaces it.
  - Not timed: designs 9r (its inference is design 6's, its loop losses are for training only) and 9t, once trained.
  - **Training cost of the loop's supervision (design 9r):** 2.34 s per step against design 6's 1.56 s over the same first 3,000 steps (data loading 0.02 s in both), +50%: the three extra refiner passes are recomputed in the backward pass. A 25% run takes about 27 h instead of 17-18. Peak 14.6 GB (o6 14.5). Design 9t starts at 1.64 s per step.
- **Training cost, from the training logs** (median time per step, one sample per GPU per step, TITAN RTX; peak memory as mmcv logs it):

| Training | Time per step | Peak memory | Note |
|---|---|---|---|
| Trunk with its tube head (s2-mln-pb, all data) | 0.94 s | 3.98 GB | two GPUs |
| r1 (25%) | 0.61 s | 4.58 GB | two GPUs |
| Design 3 control (o3c, 25%) | 1.39 s | 13.33 GB | one GPU |
| Design 6 (o6, 25%) | 1.49 s | 14.53 GB | one GPU; o6-s2 1.50 s |
| Design 8 (o8, 25%) | 1.52 s | 15.13 GB | one GPU; o8b 1.53 s |
| Design 6 / design 3 control, all data | 1.66 s / 1.54 s | 15.01 / 13.79 GB | two GPUs |

  A 25% run is 6 epochs of 7,000 steps (about 17-18 h at 1.5 s per step on one GPU); an all-data run 6 of 14,050 steps on two GPUs (about 39 h).

### 18 Nov: design 3's control on all the data, and its third seed at 25%

**Design 3's control on all the data (o3call; `work_dirs/panobench/o3call-pb`; the user's decision of 16 Nov): 12.73 / 22.23 on PanoBench's set with the trained decoding. Against design 6 on all the data (o6all, 13.13 / 22.93) the canvas's gain at full scale is +0.40 VPQ and +0.70 OccSTQ, the same as at 25%. By the reading fixed in `pb_o3call_eval.sh` it counts:** above the largest seed spread on any split (0.23 / 0.24) on PanoBench's set, with the same sign on the dev scenes (+0.49 / +0.66) and on the other scenes (+0.40 / +0.72).

| VPQ / OccSTQ | o3call, trained decoding | o3call, the paint rule at 0.3 (chosen on dev) | o3call, claims alone | o6all, trained decoding | Canvas's gain, all data (trained) | Canvas's gain at 25%, three seeds each |
|---|---|---|---|---|---|---|
| PanoBench's set | 12.73 / 22.23 | 12.61 / 22.52 | 12.30 / 21.22 | 13.13 / 22.93 | **+0.40 / +0.70** | +0.45 / +0.75 |
| Other scenes | 13.08 / 22.34 | 12.94 / 22.64 | 12.61 / 21.30 | 13.48 / 23.06 | +0.40 / +0.72 | +0.48 / +0.75 |
| Dev scenes | 11.65 / 21.64 | 11.60 / 21.92 | 11.31 / 20.76 | 12.14 / 22.30 | +0.49 / +0.66 | +0.28 / +0.73 |

- **With each run's decoding chosen on dev** (both chose the paint rule at 0.3): o6all 13.08 / 23.19 against o3call 12.61 / 22.52, +0.47 / +0.67. With the claims alone: 13.03 / 22.30 against 12.30 / 21.22, +0.73 / +1.08.
- **All the data lifts both designs alike:** design 3's control by +0.87 / +0.74 over its 25% mean of three seeds (11.86 / 21.49), design 6 by +0.82 / +0.69 (over 12.31 / 22.24). The canvas's gain neither grows nor shrinks with four times the data.
- **Other metrics, trained decoding:** forecast mIoU / IoU over 1 to 3 s 29.52 / 65.68 (o6all 29.82 / 66.06: the canvas +0.30 / +0.38); RayPQ at 1 / 2 / 4 m 13.08 / 18.22 / 21.92 (o6all 13.41 / 18.66 / 22.20: +0.33 / +0.44 / +0.28); ID switches 147 (o6all 175). The chosen decoding: forecast 29.44 / 65.61, RayPQ 13.05 / 18.22 / 22.00.
- Both pass the gate by far (r1's 10.91 / 20.89; r1's recipe on all the data 11.3 / 21.2).

**Design 3's control, third seed (o3c-s2, 25%; `pb_o3c_seed_any.sh 2`, through GPU 1's watcher): 11.82 / 21.49 on PanoBench's set (other scenes 12.13 / 21.61, dev 10.72 / 20.87; claims alone 11.39 / 20.37), within the first two seeds.** Its reading (fixed in the script): against seed 0 it moves +0.01 / -0.08 on PanoBench's set, +0.01 / -0.09 on the other scenes, -0.05 / -0.05 on dev, +0.11 / -0.11 with the claims alone, so design 3's seed spread stays at 0.14 / 0.15 on PanoBench's set (0.23 / 0.18 on any split). Forecast and RayPQ follow when GPU 1 has room.

| VPQ / OccSTQ, 25%, trained decoding | Design 6: o6, o6-s1, o6-s2 | Mean | Design 3's control: o3c, o3c-s1, o3c-s2 | Mean | Design 6's gain |
|---|---|---|---|---|---|
| PanoBench's set | 12.37 / 22.34, 12.24 / 22.10, 12.31 / 22.28 | 12.31 / 22.24 | 11.81 / 21.57, 11.95 / 21.42, 11.82 / 21.49 | 11.86 / 21.49 | **+0.45 / +0.75** |
| Other scenes | 12.71 / 22.45, 12.60 / 22.21, 12.67 / 22.43 | 12.66 / 22.36 | 12.12 / 21.70, 12.28 / 21.52, 12.13 / 21.61 | 12.18 / 21.61 | +0.48 / +0.75 |
| Dev scenes | 11.15 / 21.74, 11.01 / 21.54, 11.02 / 21.55 | 11.06 / 21.61 | 10.77 / 20.92, 10.84 / 20.86, 10.72 / 20.87 | 10.78 / 20.88 | +0.28 / +0.73 |
| PanoBench's set, claims alone | 12.12 / 21.63, 12.01 / 21.40, 12.21 / 21.62 | 12.11 / 21.55 | 11.28 / 20.48, 11.51 / 20.37, 11.39 / 20.37 | 11.39 / 20.41 | +0.72 / +1.14 |

- Design 6's gain over three seeds each is about three times either design's seed spread in VPQ (0.13, 0.14) and three to five times in OccSTQ (0.24, 0.15) on PanoBench's set and on the other scenes; on dev the VPQ gain (+0.28) is twice the spread.

### 19-20 Nov: designs 9r and 9t read, design 8b's second seed, and three idle GPUs

**Design 9r, the refiner supervised inside the loop (o9r; `pb_o9r_eval.sh`): 12.56 / 22.32 on PanoBench's set with the trained decoding, chosen on dev. By its fixed reading: no difference.** VPQ is above the gain mark (12.50) and above every seed of design 6, and +0.31 on the other scenes, but -0.05 on dev, so the same-sign condition fails; OccSTQ is level. Its forecast, what the supervision aims at, does not move.

| Trained decoding | o9r | o9t | Design 6, mean of three seeds | o9r minus design 6 | o9t minus design 6 |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.56 / 22.32 | 12.15 / 22.12 | 12.31 / 22.24 | +0.25 / +0.08 | -0.16 / -0.12 |
| Other scenes | 12.97 / 22.43 | 12.54 / 22.26 | 12.66 / 22.36 | +0.31 / +0.07 | -0.12 / -0.10 |
| Dev scenes | 11.01 / 21.73 | 10.75 / 21.41 | 11.06 / 21.61 | -0.05 / +0.12 | -0.31 / -0.20 |
| PanoBench's set, claims alone | 12.28 / 21.58 | 11.83 / 21.37 | 12.11 / 21.55 | +0.17 / +0.03 | -0.28 / -0.18 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.36 / 12.82 / 11.17 / 9.54 | 15.96 / 12.55 / 10.65 / 9.13 | 16.20 / 12.71 / 10.73 / 9.24 | +0.16 / +0.11 / +0.44 / +0.30 | -0.24 / -0.16 / -0.08 / -0.11 |
| ID switches | 147 | 146 | 135, 142, 126 | | |
| Forecast mIoU / IoU, 1 to 3 s | 29.07 / 65.22 | 28.85 / 65.12 | 28.98 / 65.23 | +0.09 / -0.01 | -0.13 / -0.11 |
| RayPQ at 1 / 2 / 4 m | 12.85 / 18.00 / 21.55 | 12.70 / 17.95 / 21.49 | 12.75 / 17.93 / 21.56 | | |

- **9r:** the dev choice kept the trained decoding (smaller margin over r1 +1.45; the rule at 0.3 and 0.7 +1.40 and +1.42; the stage off +1.10). The objects' PQ is higher at every horizon, most at 2 and 3 s (+0.44, +0.30; design 6's three seeds lie within 0.23 and 0.01 of each other there), while the forecast's mIoU moves +0.09: the supervision in the loop changed what the tokens claim more than the forecast itself. One seed: a second (o9r-s1, `pb_o9r_seed.sh 1`, reading fixed in its header: design 9r's mean against design 6's, counting above the larger seed spread with the same sign on dev and on the other scenes) trains on GPU 1 from 20 Nov.
- **9t, the tokens in lockstep with the loop (o9t; `pb_o9t_eval.sh`): 12.15 / 22.12, no difference by its reading** (neither above the gain marks nor below 12.11 / 21.86), but below design 6 on every split, at every horizon, and in the forecast. A likely reason, not measured: the tokens' early layers now read the loop's early anchors (1 to 32 points each) instead of the last layer's (128), which o1b's detector, the start of every run, was trained on; in the smoke test's first steps the token losses were 2 to 5 times o9r's (layer 0: class 0.76 against 0.15, box 0.95 against 0.43). Not repeated at first; its second and third seeds were queued on 20 and 21 Nov (`pb_o9t_seed.sh`).
- **Note 3's answer so far:** supervising the refiner inside the loop gives at most a small VPQ gain on one seed (the second seed decides; read on 21 Nov: no difference over two seeds, see "21 Nov 16:10"; on 22 Nov: no difference over three, see "22 Nov 12:30"; at full loop weight on 23 Nov: no difference either, see "23 Nov 08:45"); feeding the tokens the loop's layers does not help (over three seeds it costs 0.29 VPQ, see "23 Nov 08:55"). Neither changes SparseWorld-TC's forecast at the trunk's learning rate (1%).

**Design 8b's second seed (o8b-s1; `pb_o8b_seed.sh 1`): 11.93 / 22.34 on PanoBench's set (other scenes 12.32 / 22.47, dev 10.43 / 21.67; claims alone 11.73 / 21.65; forecast 29.02 / 65.33; RayPQ 12.66 / 17.76 / 21.48). By the reading fixed in the script: the split has no effect.** Design 8b's mean over two seeds 12.00 / 22.50 against design 8's 11.99 / 22.50: +0.01 / 0.00, against a larger seed spread of 0.14 / 0.32 (design 8b's two seeds). Both designs stand at -0.31 / +0.26 against design 6. The vehicles that enter standing are found at 3 s 9.3% of the time (o8b 9.2%, o8 8.2%, o6 2.8%; `work_dirs/panobench/o8b-s1-pb/entering.md`).

**Design 3's third seed, RayPQ:** 12.37 / 17.51 / 21.08 (o3c 12.45 / 17.57 / 21.07, o3c-s1 12.65 / 17.91 / 21.58).

**Three idle GPUs (19-20 Nov).** The queue held nothing after 9r and 9t, and the session that watched it ended; o6c-s1 (`gpu1/93_o6c_s1.sh`) failed at 03:10 on 19 Nov: GPU 1 looked free to the watcher in the minute between o8b-s1's training and its evaluation (launched outside the watcher), and the smoke test met the evaluation's three processes (CUDA out of memory, 30 MB free). GPU 1 stood idle from 06:35 on 19 Nov (27 h), GPU 0 from 17:17 (16.5 h), GPU 2 from 00:29 on 20 Nov (9 h). From 20 Nov 09:47: o6c-s1 on GPU 0 and o6c-s2 on GPU 2 (`pb_o6c_seed.sh`, the stale lock removed), o9r-s1 on GPU 1 through the watcher (`gpu1/94_o9r_s1.sh`). From now on a job on GPU 1 runs through the watcher only, so that the watcher never sees GPU 1 free in the gap between two steps of a job launched outside it.
- **Queued behind them (20 Nov 10:25), so that no GPU stands idle if no session watches:** GPU 0 after o6c-s1, design 9r's third seed (`after_o6c_s1_gpu0.sh` -> `pb_o9r_seed.sh 2`; its three-seed reading is fixed in the wrapper's header); GPU 2 after o6c-s2, design 9t's second seed (`after_o6c_s2_gpu2.sh` -> `pb_o9t_seed.sh 1`, reading in its header); GPU 1 after o9r-s1, design 8's third seed (`gpu1/95_o8_s2.sh` -> `pb_o8_seed_v2.sh 2`: pb_o8_seed.sh with copy_missing.py in place of `cp -n`, its three-seed reading in the header). All 25% runs of designs already run.

### 21 Nov: the canvas ablation over three seeds per arm

**The blind-stage control's seeds 1 and 2 (o6c-s1, o6c-s2; `pb_o6c_seed.sh`): 11.82 / 21.40 and 11.85 / 21.54 on PanoBench's set with the trained decoding, beside o6c's 11.96 / 21.56.** With them every arm of the canvas ablation has three trainings that differ in the seed alone. By the reading fixed in `pb_o6c_seed.sh` (each effect counts if larger than the largest seed spread of the arms compared, on PanoBench's set, with the same sign on the dev scenes and on the other scenes): **the canvas's gain counts, +0.43 VPQ and +0.74 OccSTQ; the second stage's own effect does not, +0.02 / +0.01. Design 6's gain over design 3 is the canvas's alone.**

| Trained decoding, 25%, mean of three seeds | Design 3's control (o3c, -s1, -s2) | Blind stage (o6c, -s1, -s2) | Design 6 (o6, -s1, -s2) | The stage alone (blind minus design 3) | The canvas (design 6 minus blind) |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 11.86 / 21.49 | 11.88 / 21.50 | 12.31 / 22.24 | +0.02 / +0.01 | **+0.43 / +0.74** |
| Other scenes | 12.18 / 21.61 | 12.23 / 21.61 | 12.66 / 22.36 | +0.05 / 0.00 | +0.43 / +0.75 |
| Dev scenes | 10.78 / 20.88 | 10.65 / 20.92 | 11.06 / 21.61 | -0.12 / +0.03 | +0.41 / +0.69 |
| PanoBench's set, claims alone | 11.39 / 20.41 | 11.40 / 20.44 | 12.11 / 21.55 | +0.01 / +0.03 | +0.71 / +1.11 |
| Forecast mIoU / IoU, 1 to 3 s | 28.55 / 65.02 | 28.54 / 64.92 | 28.98 / 65.23 | -0.01 / -0.10 | +0.44 / +0.31 |
| RayPQ at 1 / 2 / 4 m | 12.49 / 17.66 / 21.24 | 12.49 / 17.65 / 21.34 | 12.75 / 17.93 / 21.56 | 0.00 / -0.01 / +0.10 | +0.26 / +0.28 / +0.22 |
| Seed spread on PanoBench's set (VPQ / OccSTQ) | 0.14 / 0.15 | 0.14 / 0.16 | 0.13 / 0.24 | | |

- The single runs: o6c-s1 11.82 / 21.40 (other scenes 12.20 / 21.50, dev 10.42 / 20.87; claims alone 11.45 / 20.37; forecast 28.53 / 64.88; RayPQ 12.47 / 17.69 / 21.45); o6c-s2 11.85 / 21.54 (12.18 / 21.65, 10.74 / 20.96; 11.39 / 20.45; 28.54 / 65.06; 12.40 / 17.51 / 21.15). o6c-s1's dev VPQ (10.42) is the lowest of the three; the dev scenes (1,206 samples) move most between seeds (the blind stage's three: 10.42 to 10.80).
- **What it shows:** a second refiner stage trained jointly, without the tokens' boxes, reproduces design 3 to within 0.02 on both metrics and on the forecast; drawn with the boxes, it adds +0.43 / +0.74 and +0.44 forecast mIoU, at every split. So the objects' boxes fed back into the dense decoder are the cause, not the extra capacity. On all the data the canvas's gain is the same, +0.40 / +0.70 (o6all against o3call, one seed each).
- Design 6's verdict of 12 Nov 18:30 (one seed per arm: "the canvas is what does it") holds with three.

**Queue on 21 Nov 06:45 (every GPU has a job behind its current one; all 25% runs, readings fixed in the scripts):**

| GPU | Now | Then | After that |
|---|---|---|---|
| 0 | o9r-s2, design 9r's third seed (since 06:17; read about 13:00 on 22 Nov) | o9t-s2, design 9t's third seed (`after_o9r_s2_gpu0.sh`, its three-seed reading in the header) | |
| 1 | o9r-s1, design 9r's second seed (training to about 13:15; read about 17:00) | o8-s2, design 8's third seed (`gpu1/95_o8_s2.sh`) | o6-s3, design 6's fourth seed (`gpu1/96_o6_s3.sh`, `pb_o6_seed_v2.sh`: copy_missing.py, ports 2961x) |
| 2 | o9t-s1, design 9t's second seed (since 06:15; read about 03:00 on 22 Nov) | o9rw, design 9r at full weight (`after_o9t_s1_gpu2.sh` -> `pb_o9rw_run.sh`) | |

- **o9rw** (`configs/panobench/o9rw_refiner_in_loop_full_pb.py`; differs from o9r's config in `loop_weight` alone, 1/3 -> 1, checked by loading both; the config tests pass): each loop layer's losses weigh as the last layer's, as OPUS-V2 sums its per-stage losses with equal weights (Eq. 7); o9r gave the three loop layers one layer's weight together. Read as o9r against design 6's three seeds, and beside it against design 9r's seeds.
- The last of these ends about 10:00 to 11:00 on 23 Nov.

### 21 Nov 16:10: design 9r's second seed

**o9r-s1 (`pb_o9r_seed.sh 1`): 12.32 / 22.16 on PanoBench's set with the trained decoding (other scenes 12.66 / 22.28, dev 11.16 / 21.52). By the reading fixed in the script: over two seeds, supervising the refiner inside SparseWorld-TC's loop makes no difference.** Design 9r's mean is 12.44 / 22.24 against design 6's 12.31 / 22.24: +0.13 VPQ and 0.00 OccSTQ, against a mark of 0.24 on both (the larger seed spread: design 9r's two seeds differ by 0.24 VPQ, design 6's three by 0.24 OccSTQ). VPQ has the same sign on the other scenes (+0.15) and on dev (+0.02), but is below the mark; OccSTQ is -0.01 and +0.02.

| Trained decoding | o9r | o9r-s1 | Design 9r, mean of two | Design 6, mean of three | 9r minus 6 |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.56 / 22.32 | 12.32 / 22.16 | 12.44 / 22.24 | 12.31 / 22.24 | +0.13 / 0.00 (mark 0.24 / 0.24) |
| Other scenes | 12.97 / 22.43 | 12.66 / 22.28 | 12.81 / 22.36 | 12.66 / 22.36 | +0.15 / -0.01 |
| Dev scenes | 11.01 / 21.73 | 11.16 / 21.52 | 11.08 / 21.63 | 11.06 / 21.61 | +0.02 / +0.02 |
| PanoBench's set, claims alone | 12.28 / 21.58 | 12.01 / 21.45 | 12.15 / 21.51 | 12.11 / 21.55 | +0.03 / -0.03 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.36 / 12.82 / 11.17 / 9.54 | 16.21 / 12.74 / 10.77 / 9.21 | 16.29 / 12.78 / 10.97 / 9.38 | 16.19 / 12.71 / 10.73 / 9.24 | +0.09 / +0.07 / +0.24 / +0.14 |
| Forecast mIoU / IoU, 1 to 3 s | 29.07 / 65.22 | 29.04 / 65.23 | 29.06 / 65.23 | 28.98 / 65.23 | +0.07 / 0.00 |
| RayPQ at 1 / 2 / 4 m | 12.85 / 18.00 / 21.55 | 12.76 / 17.97 / 21.66 | 12.81 / 17.99 / 21.61 | 12.75 / 17.93 / 21.56 | +0.06 / +0.06 / +0.05 |
| ID switches | 147 | 156 | | 135, 142, 126 | |

- The first seed's lead in the objects' PQ at 2 and 3 s (+0.44 / +0.30) does not repeat: the second seed is +0.04 / -0.03 there, and the mean of two (+0.24 / +0.14) lies within design 9r's own seed gap (0.40 / 0.33). The forecast, which the supervision in the loop is meant to improve, is level in both seeds (mIoU +0.07, within design 6's seed range of 0.11).
- Both seeds of 9r have more ID switches than every seed of design 6 (147 and 156 against 126 to 142). This was not part of the reading, and OccSTQ, which counts switches through its association term, is level.
- **Note 3's answer, over two seeds:** supervising the refiner inside the loop changes neither the panoptic scores nor the forecast; feeding the tokens the loop's layers (9t) does not help on its one seed so far. Still running: 9r's third seed (o9r-s2, GPU 0, read about 13:00 on 22 Nov by the three-seed reading in `after_o6c_s1_gpu0.sh`, which replaces this one), 9t's second and third seeds, and o9rw (the loop layers at full weight, as OPUS-V2 weighs its stages).
- GPU 1 took design 8's third seed (o8-s2, `gpu1/95_o8_s2.sh`) through the watcher at 16:09, half a minute after o9r-s1 ended; design 6's fourth seed (`gpu1/96_o6_s3.sh`) waits behind it.
- **A third layer of the queue (21 Nov 16:45), so the GPUs do not stand idle on 23 Nov if the user's decision on the next phase is still open; all 25% runs, readings fixed in the scripts:** GPU 0 after 9t's third seed, design 3's control, fourth seed (`after_o9t_s2_gpu0.sh` -> `pb_o3c_seed_v2.sh 3`: pb_o3c_seed.sh with copy_missing.py and port 2962x); GPU 1 after design 6's fourth seed, the blind stage's fourth (`gpu1/97_o6c_s3.sh` -> `pb_o6c_seed.sh 3`); GPU 2 after o9rw, its second seed (`after_o9rw_gpu2.sh` -> `pb_o9rw_seed.sh 1`: pb_o9r_seed.sh with o9rw's config and port 2963x). With them the canvas ablation has four seeds per arm (reading in `pb_o3c_seed_v2.sh`), and o9rw two (reading in `pb_o9rw_seed.sh`). The last ends about 16:00 on 24 Nov. An approved all-data run takes their place: the wrappers are stopped and the GPU 1 file removed before they start.

### 22 Nov 02:24: design 9t's second seed

**o9t-s1 (`pb_o9t_seed.sh 1`): 11.94 / 21.91 on PanoBench's set with the trained decoding (other scenes 12.39 / 22.07, dev 10.51 / 21.12). By the reading fixed in the script: over two seeds, the tokens in lockstep with the loop lower VPQ, -0.26 against design 6, and the loss counts; OccSTQ is -0.22, just under its mark.** Design 9t's mean is 12.05 / 22.02 against design 6's 12.31 / 22.24. The marks are the larger seed spreads: VPQ 0.21 (design 9t's two seeds), OccSTQ 0.24 (design 6's three). VPQ is lower on the other scenes (-0.19) and on dev (-0.43), so the sign condition holds.

| Trained decoding | o9t | o9t-s1 | Design 9t, mean of two | Design 6, mean of three | 9t minus 6 |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.15 / 22.12 | 11.94 / 21.91 | 12.05 / 22.02 | 12.31 / 22.24 | **-0.26** / -0.22 (mark 0.21 / 0.24) |
| Other scenes | 12.54 / 22.26 | 12.39 / 22.07 | 12.47 / 22.16 | 12.66 / 22.36 | -0.19 / -0.20 |
| Dev scenes | 10.75 / 21.41 | 10.51 / 21.12 | 10.63 / 21.26 | 11.06 / 21.61 | -0.43 / -0.35 |
| PanoBench's set, claims alone | 11.83 / 21.37 | 11.68 / 21.19 | 11.75 / 21.28 | 12.11 / 21.55 | -0.36 / -0.27 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 15.96 / 12.55 / 10.65 / 9.13 | 15.74 / 12.33 / 10.38 / 8.99 | 15.85 / 12.44 / 10.51 / 9.06 | 16.19 / 12.71 / 10.73 / 9.24 | -0.34 / -0.27 / -0.22 / -0.18 |
| Forecast mIoU / IoU, 1 to 3 s | 28.85 / 65.12 | 28.77 / 65.06 | 28.81 / 65.09 | 28.98 / 65.23 | -0.17 / -0.14 |
| RayPQ at 1 / 2 / 4 m | 12.70 / 17.95 / 21.49 | 12.69 / 17.94 / 21.66 | 12.70 / 17.95 / 21.58 | 12.75 / 17.93 / 21.56 | -0.05 / +0.02 / +0.02 |
| ID switches | 146 | 124 | | 135, 142, 126 | |

- Both seeds lie below design 6's mean on every split, in the claims alone, at every horizon of the objects' PQ, and in the forecast's mIoU (both seeds' 28.85 and 28.77 lie below design 6's lowest seed, 28.93). RayPQ and the ID switches are level.
- The likely reason (19-20 Nov, not measured) stands: the tokens' early layers read the loop's early anchors (1 to 32 points each) instead of the last layer's 128, which o1b's detector, the start of every run, was trained on.
- **Note 3's answer, over two seeds each:** supervising the refiner inside SparseWorld-TC's loop makes no difference (9r: +0.13 / 0.00); putting the tokens in lockstep with the loop costs VPQ (9t: -0.26 / -0.22). Neither moves the forecast up. The third seeds are read by the three-seed readings fixed in the wrappers: 9r's today about 13:00 (`after_o6c_s1_gpu0.sh`), 9t's on 23 Nov about 11:00 (`after_o9r_s2_gpu0.sh`).
- GPU 2 took o9rw (`pb_o9rw_run.sh`, the loop layers at full weight) at 02:25, a minute after o9t-s1 ended; it ends about 10:00 on 23 Nov.

### 22 Nov: the user's go-ahead: design 6's second all-data training, the decoder run once, no feedback version

**The user's decisions (22 Nov, "go ahead" on the three proposals of that morning):** (1) design 6 trained on all the data a second time, so that the headline has a seed spread; (2) the token decoder's duplicate run removed; (3) no feedback version for note 3 (over two seeds, neither 9r nor 9t gained).

**Design 6's second all-data training (o6all-s1; `work_dirs/queues/o6all_seed.sh 1`).** o6all_run.sh's recipe and checks with `--override seed=1` (GPUs 0 and 2, one sample each, batch 2, 6 epochs of every training sample from o1b-pb, the trunk guard at 23.6, port 29641), then `pb_o6all_eval_v2.sh` (pb_o6all_eval.sh's decodings and dev rule, copying with copy_missing.py). Its reading, fixed in the script's header before it trains: (1) the headline becomes the mean of o6all and o6all-s1 with the trained decoding, reported with both runs; (2) what four times the data adds: that mean minus design 6's 25% mean over all its seeds; (3) the canvas at full scale: that mean minus o3call (12.73 / 22.23). (2) and (3) count above the larger seed spread involved, on PanoBench's set, with the same sign on dev and on the other scenes.
- It starts when GPU 0 (9r's third seed, then 9t's third) and GPU 2 (o9rw) have both ended, about 09:00 on 23 Nov (`after_o9t_s2_o9rw_gpu02.sh`, waiting on their done-files and PIDs); with o6all's 39 h of training and 3 h of evaluation, the result comes about 03:00 on 25 Nov. Starting today would have meant stopping o9rw six hours in, or a two-GPU job on GPU 1 (another user's GPU); the next gate (18 Dec) leaves the day.
- The 25% fillers queued behind GPUs 0 and 2 on 21 Nov were stopped before they started: design 3's fourth seed moved to GPU 1's queue (`gpu1/98_o3c_s3.sh`), o9rw's second seed waits for o9rw's reading.

**The token decoder runs once per sample at test time (`ObjectTokenHead._decode` / `_decoder`).** Its output is kept in `outs['obj_decoded_test']` per sample, head and ring setting (the one test option it reads); in training nothing is kept. Before, it ran for the canvas's boxes (token_boxes) and again in predict, and once more for each decoding infer_sweep.py compares on one forward pass: 2 runs per sample in plain inference, 6 in design 6's five-decoding sweep, now 1.
- **Tests:** two new CPU tests in `tests/test_object_token_head.py`: the decoder runs once per sample, ring setting and head, and on every call in training (where the test's kept output is dropped); the canvas's boxes and predict read the same decoding (a decoder whose n-th run puts the surest token at x = n m: both at 1 m, where the old code saved 2 m). Five mutations on a copy of `_decode` are each caught (no cache; the key without the ring; without the head; a cache in training; training keeping the test's), and a no-op patch passes. The head's, the canvas's and the motion oracle's tests pass (69 before the two new ones).
- **On real samples (`tools/panoptic/analysis/decode_once_check.py`, 20 dev samples, three passes each from a freshly loaded checkpoint):** the decoder is not bit-reproducible on the GPU: two runs on the same inputs, one right after the other, differ by up to 7e-4 in a box parameter (o6) and 0.02 (o8). So no two runs of the model repeat bit for bit, old code or new. Keeping one decoding changed the outputs about as much as running the old code twice:

| 20 dev samples | o6: old code, two runs | o6: old against kept | o8: old code, two runs | o8: old against kept |
|---|---|---|---|---|
| Samples where a voxel's class changed | 3 | 1 | 3 | 4 |
| Samples where a voxel's ID changed | 1 | 1 | 0 | 0 |
| Samples with another number of voxels (a painted box's voxels) | 1 | 1 | 3 | 0 |
| Largest share of a frame's voxels changed | 3e-6 | 3e-6 | 3e-6 | 3e-6 |
| Largest change of a saved 0 s box centre | 1.5e-4 m | 2.9e-5 m | 75 m (two near-equal scores swap places in the saved list) | 1.4e-4 m |

- So the scores of runs evaluated from 22 Nov (o9r-s2, o8-s2 and later) and before differ by the decoding only within the model's own run-to-run variation. The repro check of the smoke tests already allows such noise (0.2% of a frame's voxels).
- **Timing:** `gpu1/955_timing_decode.sh` runs ahead of design 6's fourth seed when design 8's third seed frees GPU 1 (about 13:30; the watcher starts a job only on an empty GPU 1): designs 6 and 8 as now and as before (`time_models.py --every-call`, which also times the decoder's own runs as 'token decoder'), 10 warm-up and 60 timed dev samples each, in one window.

**Queue on 22 Nov 09:30:**

| GPU | Now | Then | After that |
|---|---|---|---|
| 0 | o9r-s2, 9r's third seed (training to about 10:05; read about 13:00) | o9t-s2, 9t's third seed (`after_o9r_s2_gpu0.sh`) | o6all-s1 with GPU 2, from about 09:00 on 23 Nov |
| 1 | o8-s2, design 8's third seed (training to about 10:30; read about 13:30) | the decoder timing (about 20 min), then o6-s3, design 6's fourth seed | o6c-s3, then o3c-s3: the canvas ablation's fourth seeds |
| 2 | o9rw, 9r at full weight (to about 09:00 on 23 Nov) | o6all-s1 with GPU 0 | |

### 22 Nov 12:30: design 9r's third seed

**o9r-s2 (`pb_o9r_seed.sh 2`): 12.46 / 22.19 on PanoBench's set with the trained decoding (other scenes 12.91 / 22.34, dev 10.76 / 21.48). By the three-seed reading fixed in `after_o6c_s1_gpu0.sh`: supervising the refiner inside SparseWorld-TC's loop makes no difference.** Design 9r's mean of three is 12.45 / 22.22 against design 6's 12.31 / 22.24: +0.14 VPQ and -0.02 OccSTQ, against a mark of 0.24 on both (the larger seed spread: design 9r's three seeds span 0.24 VPQ, design 6's three 0.24 OccSTQ). VPQ also fails the sign condition: +0.19 on the other scenes, -0.09 on dev. This replaces the two-seed reading of 21 Nov 16:10, with the same verdict.

| Trained decoding | o9r | o9r-s1 | o9r-s2 | Design 9r, mean of three | Design 6, mean of three | 9r minus 6 |
|---|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.56 / 22.32 | 12.32 / 22.16 | 12.46 / 22.19 | 12.45 / 22.22 | 12.31 / 22.24 | +0.14 / -0.02 (mark 0.24 / 0.24) |
| Other scenes | 12.97 / 22.43 | 12.66 / 22.28 | 12.91 / 22.34 | 12.85 / 22.35 | 12.66 / 22.36 | +0.19 / -0.01 |
| Dev scenes | 11.01 / 21.73 | 11.16 / 21.52 | 10.76 / 21.48 | 10.97 / 21.58 | 11.06 / 21.61 | -0.09 / -0.03 |
| PanoBench's set, claims alone | 12.28 / 21.58 | 12.01 / 21.45 | 12.25 / 21.51 | 12.18 / 21.51 | 12.11 / 21.55 | +0.07 / -0.03 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.36 / 12.82 / 11.17 / 9.54 | 16.21 / 12.74 / 10.77 / 9.21 | 16.33 / 12.82 / 10.98 / 9.36 | 16.30 / 12.79 / 10.98 / 9.37 | 16.19 / 12.71 / 10.73 / 9.24 | +0.11 / +0.09 / +0.25 / +0.13 |
| Forecast mIoU / IoU, 1 to 3 s | 29.07 / 65.22 | 29.04 / 65.23 | 28.99 / 65.25 | 29.03 / 65.23 | 28.98 / 65.23 | +0.05 / +0.01 |
| RayPQ at 1 / 2 / 4 m | 12.85 / 18.00 / 21.55 | 12.76 / 17.97 / 21.66 | 12.54 / 17.80 / 21.31 | 12.72 / 17.92 / 21.51 | 12.75 / 17.93 / 21.56 | -0.03 / -0.01 / -0.05 |
| ID switches | 147 | 156 | 135 | | 135, 142, 126 | |

- The objects' PQ at 2 and 3 s stays above design 6 in the mean (+0.25 / +0.13), within design 9r's own seed spread there (0.40 / 0.33); the third seed lies between the first two. The forecast, which the supervision in the loop is meant to improve, is level in all three seeds (mIoU +0.05, within design 6's seed range of 0.11), and so is RayPQ.
- The third seed has 135 ID switches, as many as design 6's first seed; the two-seed remark that 9r switches more than every seed of design 6 no longer holds (mean 146 against 134; OccSTQ, which counts switches, is level).
- o9r-s2 was evaluated with the token decoder run once per sample (22 Nov); that changes the outputs only within the model's run-to-run variation (section above).
- **Note 3's answer, 9r over three seeds:** supervising the refiner inside the loop changes neither the panoptic scores nor the forecast. 9t's third seed (o9t-s2, `after_o9r_s2_gpu0.sh` -> `pb_o9t_seed.sh 2`) started its smoke test on GPU 0 at 12:32, two minutes after o9r-s2 ended; it ends about 09:00 on 23 Nov (o9t-s1 took 20 h from smoke test to done), about when o9rw ends on GPU 2 (epoch 2 of 6 at 11:44, 4.65 h per epoch, then 2.4 h of evaluation).

### 22 Nov 14:00: design 8's third seed

**o8-s2 (`pb_o8_seed_v2.sh 2`): 12.09 / 22.56 on PanoBench's set with the trained decoding (other scenes 12.50 / 22.73, dev 10.66 / 21.75). By the three-seed reading fixed in the script: design 8's trade is a result.** Design 8's mean of three is 12.02 / 22.52 against design 6's 12.31 / 22.24: VPQ -0.29 (mark 0.17, design 8's range; design 6's is 0.13) and OccSTQ +0.28 (mark 0.24, design 6's range; design 8's is 0.23), with the same signs on dev (-0.31 / +0.27) and on the other scenes (-0.27 / +0.28). The OccSTQ margin stays narrow, 0.04 over the mark (unrounded +0.276 against 0.234), as it was over two seeds.

| Trained decoding | o8 | o8-s1 | o8-s2 | Design 8, mean of three | Design 6, mean of three | 8 minus 6 |
|---|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 11.92 / 22.61 | 12.05 / 22.38 | 12.09 / 22.56 | 12.02 / 22.52 | 12.31 / 22.24 | **-0.29 / +0.28** (mark 0.17 / 0.24) |
| Other scenes | 12.27 / 22.68 | 12.40 / 22.51 | 12.50 / 22.73 | 12.39 / 22.64 | 12.66 / 22.36 | -0.27 / +0.28 |
| Dev scenes | 10.79 / 22.17 | 10.79 / 21.72 | 10.66 / 21.75 | 10.75 / 21.88 | 11.06 / 21.61 | -0.31 / +0.27 |
| PanoBench's set, claims alone | 11.66 / 21.85 | 11.80 / 21.69 | 11.86 / 21.85 | 11.77 / 21.80 | 12.11 / 21.55 | -0.34 / +0.25 |
| PanoBench's set, ring off | 12.04 / 22.05 | 12.07 / 21.86 | 12.13 / 21.94 | 12.08 / 21.95 | (12.31 / 22.24) | -0.23 / -0.29 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 15.65 / 12.24 / 10.46 / 9.06 | 15.78 / 12.42 / 10.66 / 9.09 | 15.71 / 12.57 / 10.69 / 9.09 | 15.72 / 12.41 / 10.60 / 9.08 | 16.19 / 12.71 / 10.73 / 9.24 | -0.48 / -0.30 / -0.13 / -0.16 |
| Forecast mIoU / IoU, 1 to 3 s | 28.99 / 65.29 | 29.02 / 65.30 | 29.05 / 65.44 | 29.02 / 65.34 | 28.98 / 65.23 | +0.04 / +0.12 |
| RayPQ at 1 / 2 / 4 m | 12.64 / 17.61 / 21.27 | 12.56 / 17.83 / 21.50 | 12.64 / 17.89 / 21.60 | 12.61 / 17.78 / 21.46 | 12.75 / 17.93 / 21.56 | -0.14 / -0.15 / -0.10 |
| ID switches | 172 | 142 | 143 | | 135, 142, 126 | |
| Entering objects found at 1 / 2 / 3 s | 5.80 / 3.69 / 2.39% | 5.50 / 3.66 / 2.38% | 5.47 / 3.57 / 2.18% | 5.59 / 3.64 / 2.32% | 2.17 / 1.26 / 0.79% (o6, o6-s1) | +3.4 / +2.4 / +1.5 |

- Entering objects: from `o8-s2-pb/entering.md` (all objects that enter after 0 s, moving, standing and once seen; counts weighted from the table's shares, so good to about 0.05%). All three seeds of design 8 find about three times as many as design 6 at every horizon.
- Where the trade comes from (a reading of the table, not part of the fixed reading): with the ring tokens left out at test time, design 8 is below design 6 on both values (-0.23 / -0.29), and its objects' PQ at 0 s is 0.41 lower with the ring off (15.78 against 16.19; with the ring on 15.72, so the ring tokens change it by only -0.06 there; design 6's three seeds span 0.15). So the ring tokens carry the OccSTQ gain at test time (+0.57 OccSTQ, -0.06 VPQ against the ring off), and the grid tokens of the model trained with them are weaker than design 6's.
- o8-s2 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation; o8 and o8-s1 ran the old code.
- GPU 1 went on to the decoder timing at 14:01 (`gpu1/955_timing_decode.sh`), then design 6's fourth seed (`gpu1/96_o6_s3.sh`).

### 22 Nov 14:15: the token decoder run once, timed; design 6's fourth seed re-queued

**`gpu1/955_timing_decode.sh` (14:01-14:13; `work_dirs/panobench/timing/decode_once_gpu1.json` and `every_call_gpu1.json`; GPU 1 to itself after every sample, 0.00-0.01 GB left before each model; 60 dev samples after 10 warm-up from the start of scene-0268, batch 1, TITAN RTX): running the token decoder once saves 43 ms per sample in design 6 and 57 ms in design 8.**

| Inference per sample | Run once (now): total (sd) | Every call (before 22 Nov): total (sd) | Saved | SparseWorld-TC's parts, now / before | Token decoder, all its runs, now / before | Instance step (with the decoder run inside it before), now / before |
|---|---|---|---|---|---|---|
| Design 6 (o6) | 609 ms (43) | 652 ms (45) | 43 ms (6.6%) | 160 / 161 ms | 38 / 76 ms | 252 / 294 ms |
| Design 8 (o8) | 631 ms (42) | 688 ms (43) | 57 ms (8.3%) | 162 / 163 ms | 47 / 93 ms | 257 / 307 ms |

- The decoder's time halves, one run instead of two, and the totals fall by about one run (38 and 47 ms; a 60-sample mean has a standard error of about 6 ms). SparseWorld-TC's own parts are unchanged (160-163 ms; 161-162 in 18 Nov's window), and so is the peak memory (4.54 / 4.59 GB).
- The old code timed here agrees with 18 Nov's window on GPU 0 (652 against 657 ms, 688 against 682), so the two windows are comparable.
- **Design 6 now takes 609 ms per sample, 3.8 times SparseWorld-TC's own 162 ms (4.1 before); design 8 631 ms, 3.9 times (4.2 before).** Design 9r infers as design 6 does. The tube head, r1 and design 3 are unchanged: they ran the decoder once already.

**Design 6's fourth seed failed to start, and is queued again.** At 14:13 the watcher started `gpu1/96_o6_s3.sh`, which exited at once: `pb_o6_seed_v2.sh` kept v1's guard "GPU 0 or 2 only" (its usage line said 0, 1 or 2; I did not check the guard when I queued it on GPU 1 on 21 Nov). The watcher went on to the blind stage's fourth seed (`97_o6c_s3.sh`, 14:14), so GPU 1 did not stand idle. `pb_o6_seed_v3.sh` is v2 with the guard opened to GPU 1, nothing else changed; `gpu1/97a_o6_s3.sh` runs it after o6c-s3 and before design 3's fourth seed (98). Nothing of o6-s3 had been made (no lock, no work dir). New order on GPU 1: o6c-s3 to about 10:30 on 23 Nov, o6-s3 to about 06:30 on 24 Nov, o3c-s3 to about 02:30 on 25 Nov.

### 23 Nov 08:45: design 9r at full loop weight

**o9rw (`pb_o9rw_run.sh`, seed 0 as o9r; each loop layer's losses weigh as the last layer's): 12.33 / 22.20 on PanoBench's set with the trained decoding (other scenes 12.67 / 22.30, dev 11.22 / 21.67). By the reading fixed in the script: no difference.** A gain needed VPQ above 12.50 or OccSTQ above 22.58 (design 6's highest seed plus its seed spread), a loss VPQ below 12.11 or OccSTQ below 21.86 (its lowest seed minus the spread); o9rw lies inside on both, +0.02 / -0.04 against design 6's mean of three. Against design 9r's three seeds (one layer's weight for the three loop layers together) it is -0.12 / -0.02, within 9r's own seed range (0.24 / 0.16): the full weight changes nothing either.

| Trained decoding | o9rw | Design 9r, mean of three (o9r, o9r-s1, o9r-s2) | Design 6, mean of three | o9rw minus 6 | o9rw minus 9r |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.33 / 22.20 | 12.45 / 22.22 | 12.31 / 22.24 | +0.02 / -0.04 | -0.12 / -0.02 |
| Other scenes | 12.67 / 22.30 | 12.85 / 22.35 | 12.66 / 22.36 | +0.01 / -0.06 | -0.17 / -0.05 |
| Dev scenes | 11.22 / 21.67 | 10.97 / 21.58 | 11.06 / 21.61 | +0.16 / +0.06 | +0.25 / +0.09 |
| PanoBench's set, claims alone | 11.96 / 21.43 | 12.18 / 21.51 | 12.11 / 21.55 | -0.16 / -0.12 | -0.22 / -0.08 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.24 / 12.77 / 10.76 / 9.19 | 16.30 / 12.79 / 10.98 / 9.37 | 16.19 / 12.71 / 10.73 / 9.24 | +0.05 / +0.06 / +0.03 / -0.04 | -0.06 / -0.03 / -0.21 / -0.18 |
| Forecast mIoU / IoU, 1 to 3 s | 29.01 / 65.10 | 29.03 / 65.23 | 28.98 / 65.23 | +0.03 / -0.13 | -0.02 / -0.13 |
| RayPQ at 1 / 2 / 4 m | 12.85 / 17.97 / 21.47 | 12.72 / 17.92 / 21.51 | 12.75 / 17.93 / 21.56 | +0.10 / +0.04 / -0.09 | +0.13 / +0.05 / -0.04 |
| ID switches | 145 | 147, 156, 135 | 135, 142, 126 | | |

- The forecast, which the loop's losses aim at, is level: mIoU 29.01 against 28.98 (design 6) and 29.03 (9r); IoU 0.13 lower than both, within design 6's seed range of 0.16. Weighing the loop layers three times as heavily does not move the forecast.
- One seed only. The rule above was written for one run against design 6's three seeds, and the run sits at design 6's mean; more seeds are unlikely to change the answer. GPUs 0 and 2 go to design 6's second all-data training next; o9rw's second and third seeds are queued behind it only as fillers (see "23 Nov 08:55").
- o9rw was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation.
- **Note 3's answer for 9r is complete:** supervising the refiner inside SparseWorld-TC's loop changes neither the panoptic scores nor the forecast, at a third of a layer's weight per loop layer (three seeds) and at a full layer's weight (one seed). 9t's third seed is read next.

### 23 Nov 08:55: design 9t's third seed

**o9t-s2 (`pb_o9t_seed.sh 2`): 11.96 / 22.00 on PanoBench's set with the trained decoding (other scenes 12.41 / 22.16, dev 10.30 / 21.20). By the three-seed reading fixed in `after_o9r_s2_gpu0.sh`: the tokens in lockstep with SparseWorld-TC's loop lower VPQ, and the loss counts; the OccSTQ loss stays just under its mark.** Design 9t's mean of three is 12.02 / 22.01 against design 6's 12.31 / 22.24. VPQ: -0.29 against a mark of 0.21 (the larger seed spread: design 9t's three seeds span 0.21, design 6's 0.13), lower on dev (-0.54) and on the other scenes (-0.21). OccSTQ: -0.23 against a mark of 0.24 (design 6's spread; 9t's is 0.21), unrounded -0.230 against 0.234, so it does not count, though its sign is the same on dev (-0.37) and on the other scenes (-0.20). This replaces the two-seed reading of 22 Nov 02:24 (-0.26 / -0.22), with the same verdict.

| Trained decoding | o9t | o9t-s1 | o9t-s2 | Design 9t, mean of three | Design 6, mean of three | 9t minus 6 |
|---|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.15 / 22.12 | 11.94 / 21.91 | 11.96 / 22.00 | 12.02 / 22.01 | 12.31 / 22.24 | **-0.29** / -0.23 (mark 0.21 / 0.24) |
| Other scenes | 12.54 / 22.26 | 12.39 / 22.07 | 12.41 / 22.16 | 12.45 / 22.16 | 12.66 / 22.36 | -0.21 / -0.20 |
| Dev scenes | 10.75 / 21.41 | 10.51 / 21.12 | 10.30 / 21.20 | 10.52 / 21.24 | 11.06 / 21.61 | -0.54 / -0.37 |
| PanoBench's set, claims alone | 11.83 / 21.37 | 11.68 / 21.19 | 11.72 / 21.23 | 11.74 / 21.26 | 12.11 / 21.55 | -0.37 / -0.28 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 15.96 / 12.55 / 10.65 / 9.13 | 15.74 / 12.33 / 10.38 / 8.99 | 15.82 / 12.34 / 10.41 / 8.93 | 15.84 / 12.41 / 10.48 / 9.02 | 16.19 / 12.71 / 10.73 / 9.24 | -0.35 / -0.30 / -0.25 / -0.22 |
| Forecast mIoU / IoU, 1 to 3 s | 28.85 / 65.12 | 28.77 / 65.06 | 28.78 / 65.28 | 28.80 / 65.15 | 28.98 / 65.23 | -0.18 / -0.07 |
| RayPQ at 1 / 2 / 4 m | 12.70 / 17.95 / 21.49 | 12.69 / 17.94 / 21.66 | 12.38 / 17.66 / 21.23 | 12.59 / 17.85 / 21.46 | 12.75 / 17.93 / 21.56 | -0.16 / -0.08 / -0.10 |
| ID switches | 146 | 124 | 142 | | 135, 142, 126 | |

- Every seed of design 9t is below every seed of design 6 in VPQ (11.94-12.15 against 12.24-12.37) and in the objects' PQ at each horizon from 0 to 3 s.
- Outside the fixed reading: the forecast's mIoU over 1 to 3 s is lower in all three seeds of 9t (28.77-28.85 against design 6's 28.93-29.04; mean -0.18, larger than either design's mIoU range, 0.08 and 0.11). In 9t the tokens read the loop's intermediate layers and their losses reach those layers' anchor features (`anchor_grad=1.0`; design 6's tokens send no gradient into the trunk), at the trunk's 1% learning rate. The forecast moves the wrong way, a little; which of the two settings causes it was not tested.
- o9t-s2 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation.
- **Note 3's answer, complete:** neither form of feedback from the loop helps. Supervising the refiner inside the loop changes nothing (9r: three seeds at a third of a layer's weight, one at full weight); putting the tokens in lockstep with the loop costs 0.29 VPQ over three seeds, and nothing gains on OccSTQ or the forecast. As the user decided on 22 Nov, no feedback version follows.
- GPUs 0 and 2 started design 6's second all-data training (o6all-s1, `o6all_seed.sh 1` from `after_o9t_s2_o9rw_gpu02.sh`): the smoke test from 08:53 passed all three checks (o6's checkpoint reproduces o6's saved classes and IDs, 0.000% of a frame's voxels differ; the trunk's forecast unchanged; 8 training steps at 14.7 GB peak), training from 08:59 (1.81 s per step at step 50; o6all took 39 h to train), so the result comes about 03:30 on 25 Nov.
- **Queued behind it (23 Nov 09:15), so that no GPU stands idle on 25 Nov if no all-data run is approved by then; all 25% runs of designs already run, readings fixed in the scripts before they train:**
  - GPU 1, after design 3's fourth seed (98): design 8's fourth seed (`gpu1/99_o8_s3.sh` -> `pb_o8_seed_v2.sh 3`, port 29573). With o6-s3, designs 8 and 6 then have four seeds each; the four-seed reading in the job's header replaces the three-seed one of 22 Nov, whose OccSTQ margin was 0.04.
  - GPU 2, when o6all-s1's training ends (about 00:30 on 25 Nov; the evaluation then runs on GPU 0 alone): o9rw's second seed (`after_o6all_s1_gpu2.sh`, PID 3454140 -> `pb_o9rw_seed.sh 1`, port 29631).
  - GPU 0, when o6all-s1's evaluation ends (about 03:30 on 25 Nov): o9rw's third seed (`after_o6all_s1_gpu0.sh`, PID 3454144 -> `pb_o9rw_seed.sh 2`, port 29632). The three-seed reading of 9r at full weight is fixed in `after_o6all_s1_gpu2.sh`'s header.
  - The two o9rw seeds are fillers: if the user approves another all-data run for GPUs 0 and 2, their wrappers are stopped before they start.

### 23 Nov 10:40: the blind stage's fourth seed

**o6c-s3 (`gpu1/97_o6c_s3.sh` -> `pb_o6c_seed.sh 3`): 11.94 / 21.60 on PanoBench's set with the trained decoding (other scenes 12.37 / 21.74, dev 10.37 / 20.93), within the first three seeds.** The blind stage's mean of four is 11.89 / 21.52 (range 0.14 / 0.21), against 11.88 / 21.50 over three. The canvas ablation is read at four seeds per arm by the rule in `pb_o3c_seed_v2.sh`'s header once design 6's fourth seed (o6-s3, GPU 1 from 10:39, about 07:00 on 24 Nov) and design 3's (o3c-s3, about 02:30 on 25 Nov) are in; until then the three-seed reading of 21 Nov stands.

| Trained decoding | o6c | o6c-s1 | o6c-s2 | o6c-s3 | Blind stage, mean of four | Design 6, mean of three | Design 3's control, mean of three |
|---|---|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 11.96 / 21.56 | 11.82 / 21.40 | 11.85 / 21.54 | 11.94 / 21.60 | 11.89 / 21.52 | 12.31 / 22.24 | 11.86 / 21.49 |
| Other scenes | 12.31 / 21.69 | 12.20 / 21.50 | 12.18 / 21.65 | 12.37 / 21.74 | 12.26 / 21.64 | 12.66 / 22.36 | 12.18 / 21.61 |
| Dev scenes | 10.80 / 20.92 | 10.42 / 20.87 | 10.74 / 20.96 | 10.37 / 20.93 | 10.58 / 20.92 | 11.06 / 21.61 | 10.78 / 20.88 |
| Forecast mIoU / IoU, 1 to 3 s | 28.55 / 64.82 | 28.53 / 64.88 | 28.54 / 65.06 | 28.63 / 64.99 | 28.56 / 64.94 | 28.98 / 65.23 | 28.55 / 65.02 |

- So far, at four seeds of the blind stage against three of the other arms: the canvas's gain (design 6 minus the blind stage) +0.41 / +0.72, the stage's own effect (the blind stage minus design 3) +0.04 / +0.03, as on 21 Nov.
- o6c-s3 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation.

### 24 Nov 07:11: design 6's fourth seed

**o6-s3 (`gpu1/97a_o6_s3.sh` -> `pb_o6_seed_v3.sh 3`): 12.36 / 22.31 on PanoBench's set with the trained decoding (other scenes 12.83 / 22.45, dev 10.59 / 21.57), within the first three seeds on PanoBench's set.** Design 6 now rests on four trainings that differ in the seed alone. As its script's header fixed, the four-seed mean, range and standard deviation are reported beside the three-seed ones (for the thesis's main table), and the readings already made stay as they were made.

| Design 6, trained decoding | o6 | o6-s1 | o6-s2 | o6-s3 | Mean of four (three) | Range of four (three) | SD of four |
|---|---|---|---|---|---|---|---|
| PanoBench's set, VPQ | 12.37 | 12.24 | 12.31 | 12.36 | 12.32 (12.31) | 0.12 (0.12) | 0.06 |
| PanoBench's set, OccSTQ | 22.34 | 22.10 | 22.28 | 22.31 | 22.26 (22.24) | 0.23 (0.23) | 0.10 |
| Other scenes, VPQ / OccSTQ | 12.71 / 22.45 | 12.60 / 22.21 | 12.67 / 22.43 | 12.83 / 22.45 | 12.70 / 22.39 (12.66 / 22.36) | 0.24 / 0.24 | 0.10 / 0.12 |
| Dev scenes, VPQ / OccSTQ | 11.15 / 21.74 | 11.01 / 21.54 | 11.02 / 21.55 | 10.59 / 21.57 | 10.94 / 21.60 (11.06 / 21.61) | 0.55 / 0.20 | 0.24 / 0.09 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.26 / 12.75 / 10.86 / 9.24 | 16.11 / 12.66 / 10.63 / 9.24 | 16.22 / 12.73 / 10.70 / 9.23 | 16.05 / 12.68 / 10.98 / 9.40 | 16.16 / 12.70 / 10.79 / 9.28 | 0.21 / 0.09 / 0.34 / 0.18 | |
| Forecast mIoU / IoU, 1 to 3 s | 29.04 / 65.26 | 28.93 / 65.13 | 28.98 / 65.29 | 29.08 / 65.35 | 29.01 / 65.26 | 0.15 / 0.22 | |
| RayPQ at 1 / 2 / 4 m | 12.93 / 18.08 / 21.69 | 12.73 / 17.94 / 21.60 | 12.59 / 17.77 / 21.39 | 12.70 / 17.77 / 21.28 | 12.74 / 17.89 / 21.49 | 0.34 / 0.31 / 0.41 | |
| ID switches | 135 | 142 | 126 | 144 | | | |

- The reference hardly moves: 12.32 / 22.26 against 12.31 / 22.24, the range on PanoBench's set unchanged (unrounded 0.124 / 0.234).
- The dev scenes are the noisiest split: o6-s3's dev VPQ (10.59) is 0.42 below the next seed, while it is the best of the four on the other scenes (12.83). Dev's 1,206 samples serve only for choosing decodings, and the readings ask for the same sign on dev and on the other scenes, never a dev value alone.
- Not readings (those already made stand): against the four-seed mean, design 9r is +0.13 / -0.03 (three-seed reading: no difference) and design 9t -0.30 / -0.25 (three-seed reading: the VPQ loss counts, the OccSTQ loss stays under its mark of 0.24 on design 6's three seeds; against four, -0.25 would be over it, but the reading was fixed on three). Design 8 is -0.30 / +0.26 against four; its four-seed reading comes with o8-s3 (`gpu1/99_o8_s3.sh`).
- The canvas ablation, so far at four seeds for design 6 and the blind stage and three for design 3: the canvas's gain +0.43 / +0.73, design 6 over design 3 +0.46 / +0.76. Read by the rule in `pb_o3c_seed_v2.sh` when o3c-s3 is in (GPU 1 since 07:12, about 02:30 on 25 Nov).
- o6-s3 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation.

### 25 Nov 01:54: the canvas ablation at four seeds per arm

**o3c-s3 (`gpu1/98_o3c_s3.sh` -> `pb_o3c_seed_v2.sh 3`): 11.89 / 21.52 on PanoBench's set with the trained decoding (other scenes 12.28 / 21.66, dev 10.49 / 20.84), within design 3's first three seeds. With it every arm has four trainings that differ in the seed alone, and by the rule fixed in `pb_o3c_seed_v2.sh`'s header: the canvas's gain counts, the second stage without the canvas does nothing, and design 6's gain over design 3 counts.** This replaces the three-seed reading of 21 Nov, with the same verdicts.

| Trained decoding, mean of four | Design 6 (o6 to o6-s3) | Blind stage (o6c to o6c-s3) | Design 3's control (o3c to o3c-s3) |
|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 12.32 / 22.26 | 11.89 / 21.52 | 11.87 / 21.50 |
| Seed range | 0.12 / 0.23 | 0.14 / 0.21 | 0.14 / 0.16 |
| Other scenes | 12.70 / 22.39 | 12.26 / 21.64 | 12.20 / 21.62 |
| Dev scenes | 10.94 / 21.60 | 10.58 / 20.92 | 10.70 / 20.87 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 16.16 / 12.70 / 10.79 / 9.28 | 15.64 / 12.25 / 10.43 / 8.91 | 15.65 / 12.19 / 10.38 / 8.90 |
| Forecast mIoU / IoU, 1 to 3 s | 29.01 / 65.26 | 28.56 / 64.94 | 28.56 / 65.01 |
| RayPQ at 1 / 2 / 4 m | 12.74 / 17.89 / 21.49 | 12.52 / 17.66 / 21.32 | 12.47 / 17.62 / 21.22 |

| Effect (four seeds per arm) | PanoBench's set | Mark (largest range of the arms compared) | Dev | Other scenes | Verdict |
|---|---|---|---|---|---|
| The canvas: design 6 minus the blind stage | +0.43 / +0.73 | 0.14 / 0.23 | +0.36 / +0.68 | +0.44 / +0.74 | counts |
| The stage without the canvas: blind stage minus design 3 | +0.03 / +0.02 | 0.14 / 0.21 | -0.12 / +0.04 | +0.06 / +0.02 | does not count |
| Design 6 over design 3 | +0.45 / +0.76 | 0.14 / 0.23 | +0.24 / +0.73 | +0.50 / +0.76 | counts |

- The canvas's gain is three times its mark on both metrics, at every horizon of the objects' PQ (+0.51 / +0.46 / +0.36 / +0.37), in the forecast (mIoU +0.45) and in RayPQ (+0.17 to +0.23). The blind stage is level with design 3 everywhere: what design 6 adds comes from the canvas, not from the second refiner stage.
- o3c-s3 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation.

### 25 Nov 02:55: design 6's second all-data training; the headline

**o6all-s1 (`o6all_seed.sh 1`, GPUs 0 and 2, seed 1): 13.29 / 23.02 on PanoBench's set with the trained decoding (other scenes 13.74 / 23.17, dev 11.85 / 22.27). Its dev choice is the trained decoding (`o6all-s1-pb/dev/choice.log`; o6all's was the paint rule at 0.3). By the reading fixed in `o6all_seed.sh`'s header: (1) the headline is 13.21 / 22.97, the mean of the two all-data runs with the trained decoding (gap 0.16 / 0.08); (2) four times the data adds +0.89 / +0.72, and counts; (3) the canvas at full scale adds +0.48 / +0.75 over design 3's all-data control, and counts.**

| Trained decoding | o6all | o6all-s1 | Mean of two (the headline) | Design 6 at 25%, mean of four | o3call (one seed) |
|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 13.13 / 22.93 | 13.29 / 23.02 | **13.21 / 22.97** | 12.32 / 22.26 | 12.73 / 22.23 |
| Other scenes | 13.48 / 23.06 | 13.74 / 23.17 | 13.61 / 23.11 | 12.70 / 22.39 | 13.08 / 22.35 |
| Dev scenes | 12.14 / 22.30 | 11.85 / 22.27 | 11.99 / 22.29 | 10.94 / 21.60 | 11.65 / 21.64 |
| PanoBench's set, claims alone | 13.03 / 22.30 | 13.11 / 22.40 | 13.07 / 22.35 | 12.13 / 21.58 | 12.30 / 21.22 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 17.20 / 13.64 / 11.53 / 9.80 | 17.28 / 13.83 / 11.67 / 10.04 | 17.24 / 13.74 / 11.60 / 9.92 | 16.16 / 12.70 / 10.79 / 9.28 | |
| Forecast mIoU / IoU, 1 to 3 s | 29.82 / 66.06 | 29.79 / 66.09 | 29.81 / 66.08 | 29.01 / 65.26 | 29.52 / 65.68 |
| RayPQ at 1 / 2 / 4 m | 13.41 / 18.66 / 22.20 | 13.59 / 18.73 / 22.64 | 13.50 / 18.70 / 22.42 | 12.74 / 17.89 / 21.49 | 13.08 / 18.22 / 21.92 |
| ID switches | 175 | 171 | | | |

- **(1) The headline:** 13.21 / 22.97 with the trained decoding; with each run's decoding chosen on dev (o6all the rule at 0.3, 13.08 / 23.19; o6all-s1 as trained) 13.19 / 23.10. The all-data seed gap is 0.16 VPQ and 0.08 OccSTQ (unrounded 0.157 / 0.084).
- **(2) Four times the data:** +0.89 / +0.72 over design 6's four 25% seeds (12.32 / 22.26). The mark is the larger spread involved: VPQ 0.16 (the all-data gap; the 25% range is 0.12), OccSTQ 0.23 (the 25% range; the all-data gap is 0.08). Dev +1.05 / +0.69, other scenes +0.91 / +0.73. Counts.
- **(3) The canvas at full scale:** +0.48 / +0.75 over o3call (12.73 / 22.23). The mark: VPQ 0.16 (the all-data gap; design 3's 25% range is 0.14), OccSTQ 0.155 (design 3's 25% range, fixed as 0.15 in the header; the all-data gap is 0.08). Dev +0.34 / +0.65, other scenes +0.53 / +0.77. Counts. It matches the canvas's gain at 25% (design 6 over design 3, four seeds a side: +0.45 / +0.76). o3call has one seed; its all-data spread is assumed to be like design 3's at 25%.
- The dev scenes again move against the other scenes between seeds (o6all-s1 0.29 lower on dev, 0.26 higher on the others), as with o6-s3; the means are what the readings use.
- o6all-s1 was evaluated with the token decoder run once per sample (22 Nov), within the model's run-to-run variation; o6all ran the old code.

**Queue on 25 Nov 09:00 (the user has not chosen another all-data run; the 25% fillers queued on 23 Nov started on their own):**

| GPU | Now | Then |
|---|---|---|
| 0 | o9rw-s2, 9r at full weight, third seed (since 02:58; about 09:00 on 26 Nov) | design 6's fifth seed (`after_o9rw_s2_gpu0.sh` -> `pb_o6_seed_v3.sh 4`) |
| 1 | o8-s3, design 8's fourth seed (since 01:55; about 23:00 on 25 Nov) | design 9t's fourth seed (`gpu1/99b_o9t_s3.sh` -> `pb_o9t_seed.sh 3`) |
| 2 | o9rw-s1, 9r at full weight, second seed (since 00:40; about 07:00 on 26 Nov) | design 8's fifth seed (`after_o9rw_s1_gpu2.sh` -> `pb_o8_seed_v2.sh 4`) |

- The new runs aim at the two findings nearest their marks: 9t's OccSTQ loss (-0.230 against 0.234 over three seeds) and design 8's OccSTQ gain (+0.276 against 0.234). Their readings are fixed in the wrappers' headers: 9t at four seeds against design 6's mean; design 8 against design 6 at five seeds a side. All are fillers that an approved all-data run replaces (GPUs 0 and 2).

### 25 Nov 17:05: GPU 0 freed on the user's request

- **Stopped:** the user asked to free GPU 0. At 17:05 I stopped `after_o9rw_s2_gpu0.sh` (it would have started o6-s4 there) and o9rw-s2 with its whole process tree, 12 minutes into epoch 4 of 6. GPU 0 is empty (6 MiB). `epoch_1.pth` to `epoch_3.pth` stay in `o9rw-s2-pb/`, so the run can resume from epoch 3. `pb_o9rw_s2.done` records the stop, and the lock directory stays in place, so the old script cannot start on the same work dir again.
- **Nothing is queued on GPU 0** until the user says so.
- **o9rw's reading:** with two seeds (o9rw, o9rw-s1). `after_o6all_s1_gpu2.sh`'s header provides for this case: the two-seed reading in `pb_o9rw_seed.sh`'s header applies.
- **o6-s4 moves to GPU 2,** behind o8-s4: `after_o8_s4_gpu2.sh` waits for `pb_o8_s4.done` or PID 3747502, then runs `pb_o6_seed_v3.sh 4`, port 29614. So design 8's trade is still read at five seeds a side, by the rule fixed in `after_o9rw_s1_gpu2.sh`'s header, about one day later than planned (about 28 Nov).

| GPU | Now | Then |
|---|---|---|
| 0 | free (the user's request) | nothing |
| 1 | o8-s3 (about 23:00 on 25 Nov) | o9t-s3 (`gpu1/99b_o9t_s3.sh`) |
| 2 | o9rw-s1 (about 07:00 on 26 Nov) | o8-s4 (about 04:00 on 27 Nov), then o6-s4 (about 28 Nov) |

### 26 Nov 09:10: design 8's fourth seed; the trade at four seeds a side

**o8-s3 (`pb_o8_seed_v2.sh 3`, GPU 1, done at 23:44 on 25 Nov): 11.97 / 22.48 on PanoBench's set with the trained decoding (other scenes 12.39 / 22.65, dev 10.55 / 21.67). By the four-seed reading fixed in `gpu1/99_o8_s3.sh`'s header, design 8's trade stays a result. Design 8's mean of four is 12.01 / 22.51, against design 6's 12.32 / 22.26:**
- **VPQ −0.31** against a mark of 0.17 (design 8's range; design 6's is 0.12).
- **OccSTQ +0.25** against a mark of 0.234 (design 6's range; design 8's is 0.232).
- Signs: the same on dev (−0.24 / +0.23) and on the other scenes (−0.31 / +0.26).

This replaces the three-seed reading. The OccSTQ margin has narrowed again: unrounded +0.251 against 0.234, so 0.017 over the mark, against 0.042 at three seeds a side. The five-seed reading (o8-s4, o6-s4) is fixed in `after_o9rw_s1_gpu2.sh`'s header.

| Trained decoding | o8 | o8-s1 | o8-s2 | o8-s3 | Design 8, mean of four | Design 6, mean of four | 8 minus 6 |
|---|---|---|---|---|---|---|---|
| PanoBench's set, VPQ / OccSTQ | 11.92 / 22.61 | 12.05 / 22.38 | 12.09 / 22.56 | 11.97 / 22.48 | 12.01 / 22.51 | 12.32 / 22.26 | **−0.31 / +0.25** (mark 0.17 / 0.234) |
| Other scenes | 12.27 / 22.68 | 12.40 / 22.51 | 12.50 / 22.73 | 12.39 / 22.65 | 12.39 / 22.64 | 12.70 / 22.39 | −0.31 / +0.26 |
| Dev scenes | 10.79 / 22.17 | 10.79 / 21.72 | 10.66 / 21.75 | 10.55 / 21.67 | 10.70 / 21.83 | 10.94 / 21.60 | −0.24 / +0.23 |
| PanoBench's set, claims alone | 11.66 / 21.85 | 11.80 / 21.69 | 11.86 / 21.85 | 11.76 / 21.80 | 11.77 / 21.80 | 12.13 / 21.58 | −0.35 / +0.22 |
| PanoBench's set, ring off | 12.04 / 22.05 | 12.07 / 21.86 | 12.13 / 21.94 | 11.83 / 21.77 | 12.02 / 21.91 | (12.32 / 22.26) | −0.30 / −0.35 |
| Objects' PQ at 0 / 1 / 2 / 3 s | 15.65 / 12.24 / 10.46 / 9.06 | 15.78 / 12.42 / 10.66 / 9.09 | 15.71 / 12.57 / 10.69 / 9.09 | 15.62 / 12.40 / 10.51 / 9.08 | 15.69 / 12.41 / 10.58 / 9.08 | 16.16 / 12.70 / 10.79 / 9.28 | −0.47 / −0.30 / −0.21 / −0.20 |
| Forecast mIoU / IoU, 1 to 3 s | 28.99 / 65.29 | 29.02 / 65.30 | 29.05 / 65.44 | 28.92 / 65.16 | 29.00 / 65.30 | 29.01 / 65.26 | −0.01 / +0.04 |
| RayPQ at 1 / 2 / 4 m | 12.64 / 17.61 / 21.27 | 12.56 / 17.83 / 21.50 | 12.64 / 17.89 / 21.60 | 12.80 / 17.84 / 21.59 | 12.66 / 17.79 / 21.49 | 12.74 / 17.89 / 21.49 | −0.08 / −0.10 / 0.00 |
| ID switches | 172 | 142 | 143 | 146 | | | |

- **Where the trade comes from, unchanged:** o8-s3's entering objects (`o8-s3-pb/entering.md`) repeat o8's and o8-s1's.
  - Standing objects that enter the grid later, found at 1 s: 7.5% (o6 and o6-s1: 2.8%).
  - Moving ones: 2.4% (0.5%).
  - Objects seen once, entering at 2 s: 3.4% (0.9% / 0.6%).
  - The cost is the same as before: objects inside the grid are found slightly less often (PQ at 0 s −0.47).
- **The ring off** loses OccSTQ against design 6 (−0.35 over four seeds). The OccSTQ gain is the ring's.

### 26 Nov 09:15: design 9r at full weight, two seeds

**o9rw-s1 (`pb_o9rw_seed.sh 1`, GPU 2, done at 06:48): 12.29 / 22.18 on PanoBench's set with the trained decoding (other scenes 12.65 / 22.28, dev 11.11 / 21.63). By the two-seed reading fixed in `pb_o9rw_seed.sh`'s header (`after_o6all_s1_gpu2.sh`'s header provides for it, since o9rw-s2 was stopped on 25 Nov), the loop layers at full weight have no effect.** Design 9rw's mean of two, 12.31 / 22.19, against:
- **design 6's mean of four:** −0.01 / −0.07. The mark is 0.12 / 0.23 (design 6's range; 9rw's two seeds differ by 0.04 / 0.03). Dev +0.22 / +0.05 and the other scenes −0.04 / −0.10, so not even the VPQ sign agrees. Does not count.
- **design 9r's mean of three (12.45 / 22.22):** −0.14 / −0.03. The mark is 0.24 / 0.16, 9r's range. Dev +0.19 / +0.08, the other scenes −0.19 / −0.06. Does not count.
- **The forecast's mIoU / IoU over 1 to 3 s,** which the loop's losses aim at: 28.96 / 65.14, against design 6's 29.01 / 65.26 and 9r's 29.03 / 65.23. No change.

So note 3's answer holds at both weights: supervising the refiner inside the loop changes neither the panoptic scores nor the forecast. o9rw-s2 resumes from its epoch 3 on GPU 2 after o8-s4 (`pb_o9rw_s2_resume.sh`). It completes the three-seed reading fixed on 23 Nov, and gives the main table three seeds per row.

**Queue on 26 Nov 09:35 (GPU 0 stays free, the user's request of 25 and 26 Nov):**

| GPU | Now | Then |
|---|---|---|
| 0 | free | nothing |
| 1 | o9t-s3, 9t's fourth seed (since 23:44 on 25 Nov; epoch 4 at 09:00; about 20:30 on 26 Nov) | o6-s4, design 6's fifth seed (`gpu1/99c_o6_s4.sh` -> `pb_o6_seed_v3.sh 4`; about 17:30 on 27 Nov) |
| 2 | o8-s4, design 8's fifth seed (since 06:54; about 04:00 on 27 Nov) | o9rw-s2 resumed from epoch 3 (`after_o8_s4_gpu2b.sh` -> `pb_o9rw_s2_resume.sh`; about 16:00 on 27 Nov) |

- o6-s4 moved from GPU 2 (`after_o8_s4_gpu2.sh`, stopped before it started anything) to GPU 1, which frees about 8 h earlier. Design 8's five-seed reading comes about 17:30 on 27 Nov.
- The resume script runs `pb_o9rw_seed.sh`'s training overrides plus `resume_from=epoch_3.pth` (`WATCH_FROM=4`), then its evaluation, copied line for line. Its GPU guard allows GPUs 1 and 2 only.

### 30 Nov 03:10: the readings of 26-27 Nov; training paused

**Training is paused (the user, 30 Nov).** The four runs queued on 26 Nov all ended normally:

| Run | GPU | Ended |
|---|---|---|
| o9t-s3 | 1 | 20:02 on 26 Nov |
| o8-s4 | 2 | 04:23 on 27 Nov |
| o6-s4 | 1 | 16:09 on 27 Nov |
| o9rw-s2 | 2 | 20:25 on 27 Nov |

- o9rw-s2's log confirms it resumed from its checkpoint: `Resuming from work_dirs/panobench/o9rw-s2-pb/epoch_3.pth`.
- **Idle GPUs:** nothing was queued behind these runs. So GPU 1 stood idle from 16:09 on 27 Nov and GPU 2 from 20:25, about 2.5 days, against the rule of 15 Nov. GPU 0 was kept free from 25 Nov, at the user's request.
- **Pause:** at 03:10 on 30 Nov I stopped the GPU 1 watcher (`touch work_dirs/queues/gpu1/stop`). PID 706600 ended, and `watch.log` says "stopped". No queue script or training runs, and nothing is queued.
- **To resume:** remove `gpu1/stop`, start `gpu1_watch.sh` detached again, and queue jobs.

**Readings.** Each was fixed before training. All are against design 6's five seeds, because o6-s4 was in when they were made.

| Trained decoding | PanoBench's set | Other scenes | Dev | Forecast mIoU / IoU, 1 to 3 s | RayPQ at 1 / 2 / 4 m | ID switches |
|---|---|---|---|---|---|---|
| o6-s4 | 12.37 / 22.29 | 12.82 / 22.40 | 10.68 / 21.70 | 29.00 / 65.31 | 12.71 / 17.93 / 21.53 | 149 |
| o8-s4 | 12.03 / 22.55 | 12.44 / 22.66 | 10.57 / 21.94 | 29.01 / 65.28 | 12.66 / 17.68 / 21.30 | 171 |
| o9t-s3 | 12.08 / 22.20 | 12.49 / 22.34 | 10.77 / 21.49 | 28.80 / 65.03 | 12.55 / 17.79 / 21.40 | 113 |
| o9rw-s2 (resumed) | 12.36 / 22.32 | 12.69 / 22.46 | 11.19 / 21.64 | 28.99 / 65.18 | 12.69 / 17.86 / 21.44 | 172 |

1. **Design 6 over five seeds** (rule in `after_o9rw_s1_gpu2.sh`'s header): 12.33 / 22.26 on PanoBench's set.
   - Range 0.12 / 0.23, SD 0.05 / 0.09.
   - Other scenes 12.73 / 22.39, dev 10.89 / 21.62.
   - Four seeds gave 12.32 / 22.26 (SD 0.06 / 0.10). Readings already made stay as made.
2. **Design 8's trade at five seeds a side** (same header): design 8 12.01 / 22.51 against design 6's 12.33 / 22.26. **The trade stays a result**, and this replaces the four-seed reading.
   - VPQ −0.32 against a mark of 0.17 (design 8's range).
   - OccSTQ +0.25 against a mark of 0.234 (design 6's range).
   - The same signs on dev (−0.22 / +0.23) and on the other scenes (−0.33 / +0.26).
   - The OccSTQ margin is as narrow as at four seeds: unrounded +0.251 against 0.234.
   - Ring off over five seeds: 12.04 / 21.91 (−0.29 / −0.35).
   - o8-s4's entering objects repeat the earlier seeds'. Standing objects that enter later, found at 1 s: 7.1% (design 6: 2.8%). Moving ones: 2.4% (0.5%).
3. **Design 9t at four seeds** (rule in `gpu1/99b_o9t_s3.sh`): 9t 12.03 / 22.06.
   - **VPQ: the loss counts.** −0.29 (unrounded −0.295) against a mark of 0.21 (9t's range); dev −0.31, other scenes −0.27.
   - **OccSTQ: does not count.** −0.21 against a mark of 0.29. o9t-s3's 22.20 widened 9t's range from 0.21 to 0.29.
   - Beside it: forecast mIoU / IoU 28.80 / 65.12 against 29.01 / 65.27, and the objects' PQ −0.31 / −0.28 / −0.33 / −0.26 at 0 / 1 / 2 / 3 s.
   - Against design 6's four seeds the verdicts are the same (−0.29 / −0.20). This replaces the three-seed reading.
4. **9r at full weight, three seeds** (rule in `after_o6all_s1_gpu2.sh`'s header): 9rw 12.33 / 22.23. This replaces the two-seed reading.
   - Against design 6: 0.00 / −0.03 (mark 0.12 / 0.23; dev +0.28 / +0.03, other scenes −0.06 / −0.04). **No difference.**
   - Against 9r's three seeds: −0.12 / +0.01 (mark 0.24 / 0.16). No difference.
   - Forecast 28.97 / 65.15 against 29.01 / 65.27: level.

**Note 3, final:** supervising the refiner inside SparseWorld-TC's loop changes nothing, at a third of a layer's weight and at full weight (three seeds each). Running the tokens in lockstep with the loop costs VPQ (four seeds) and leaves OccSTQ within the seed spread.

**The summary page** (version 29) now:
- opens with the pause and the two open decisions;
- has a main table, each design over all its seeds;
- answers the supervisor's four notes in short form, each with a one-sentence answer first;
- keeps the older readings in a collapsed log.

### 3 Dec: proposals: moving/static forecasting metrics, and anchors that follow objects

The user asked for (1) metrics that separate moving and non-moving objects in forecasting, with the uploaded motion tools (`motion_eval/`) and "the MAPF metric" as references, and (2) ways to make the anchors move with the detected objects over time, possibly conditioned on the velocity of the boxes. Nothing is built or run yet; training stays paused.

**References read.**
- **`motion_eval/` metric A** (`README.md`, `MOTION_SPLIT.md`): occupancy IoU of the 8 movable Occ3D classes, scored separately inside moving and static box regions. Labels come from the nuScenes attributes (`vehicle.moving`, `pedestrian.moving`; cycles: rider present and displacement > 0.4 m). An instance's region is its box at t0 ∪ its box at t+k, dilated by 0.4 m, so a ghost left at the old position is penalised. The copy-GT(t0) baseline scores 63.0 static / 19.9 moving at 1 s and 49.0 / 4.0 at 3 s, so the split separates "compensating ego motion" from "forecasting".
- **`motion_eval/` metric B** (track-level accuracy of 2D motion masks, LTMS / TT-Occ): it scores camera motion masks, which no model of ours outputs. Not used, except possibly to score a future moving/standing head per track.
- **"MAPF"**, taken to be FutureDet's forecasting mAP (mAP_f; Peri et al., CVPR 2022, arXiv 2203.16297; the Argoverse challenge writes mAP_F):
  - A forecast is a TP only if it matches at the current frame and at the final step: car centre distance {0.5, 1, 2, 4} m now, {1, 2, 4, 8} m at 3 s.
  - It is ranked by detection confidence; top-K forecasts per detection.
  - AP is reported per sub-class: static (first and last box overlap), linear (constant-velocity extrapolation of the first box overlaps the last), non-linear (the rest). mAP_f averages the three.
  - A constant-position model scores 0 on moving cars, and only mAP_f ranks real forecasters above it.
  - Objects that enter after t0 are outside its scope.

**(1) Proposed metrics, on PanoBench's protocol set, all CPU, on saved predictions:**

| # | Metric | Definition | Why |
|---|---|---|---|
| M0 | Motion label of each GT object (per sample, over 0 to 3 s) | From our PanoBench box files (same IDs as the voxels) and the ego poses: **static** if the box centre's mean world speed < 0.5 m/s (the threshold of `moving_breakdown.py` and design 7); **moving, linear** if constant-velocity extrapolation of its 0 s box (its annotated velocity) overlaps its last box (FutureDet's rule); **moving, non-linear** otherwise; **entering** if not in the 0 s labels. nuScenes attributes (uploaded `nuscenes_motion_annos_val.pkl`, joined through `id_map.json`) reported as a cross-check only | Geometry is what the forecast is scored on; a "stopped" car that starts within 3 s counts as moving |
| M1 | VPQ and per-horizon PQ_th split by motion | Matching unchanged. TPs and FNs go to their GT object's split. An unmatched predicted tube goes to the split of the GT object it overlaps most; with no overlap, to the split of its own predicted motion (FutureDet's rule for predictions) | The headline panoptic metric, per split |
| M2 | OccSTQ split | OccAQ averages over GT tracks, so OccAQ_static / OccAQ_moving / OccAQ_entering are exact subsets; SQ per split from M3's regions; OccSTQ_s = sqrt(AQ_s · SQ_s) | The second gate metric, per split |
| M3 | Motion-split occupancy mIoU (metric A ported) | Per thing class, IoU inside the moving / static regions (box at 0 s ∪ box at t, +0.4 m), under PanoBench's visibility mask; mean over 1 to 3 s; plus per-object IoU in speed bins 0–1 / 1–3 / 3–8 / > 8 m/s | Needs no IDs, so it also scores SparseWorld-TC alone and r1: how much of the forecast's gain is on moving objects |
| M4 | Forecasting AP (mAP_f) per sub-class | For models with boxes (the tokens): TP if the centre matches at 0 s and at 3 s (FutureDet's thresholds), static / linear / non-linear, K = 1; extends `eval_boxes.py` | Diagnoses the box forecasts that drive the canvas, the paint rule and proposal (2) |
| B | Baselines | **copy-t0**: each model's own 0 s output moved into each future frame by ego motion only (frozen world), and the same from the 0 s labels (oracle); constant velocity for token models | Static scores should stay close to copy-t0; the moving split is where forecasting shows |

**(2) Anchors that follow objects.** Today every forecast frame restarts from the same 600 learned anchors (plus time embedding and the plan's MLN). They keep their place around the car, so anchor q is not object q over time (note 2: 29-31% same object after 1 s). Options, cheapest first:
- **P0, warp oracles (CPU, offline checks, before building anything):** rigidly move each 0 s object's voxels along (a) its true future boxes and (b) its token's predicted boxes. Score both with M1–M3 against the model's own forecast. (a) bounds what object-following geometry can give; (b) shows how much the tokens' velocity (1.9 m/s off for moving vehicles) loses of it.
- **P1, world-fixed static anchors:** move each frame's starting anchors by the ego motion (fut2cur), so a static anchor stays on the same place in the world. Small change; helps static stuff only.
- **P2, a warped-object prior for the canvas stage:** the 0 s object voxels a token claims, moved rigidly along its future boxes, drawn as extra canvas channels (shape, not only the box footprint). Reuses design 6; no trunk change.
- **P3, velocity-tied anchors in the trunk:** in frames 1 to 3 s, anchor q starts from anchor q of 0 s, moved by its own velocity and the ego motion. The velocity comes from the token whose box holds the anchor, or from a small velocity head supervised by the box velocity of the object its points lie on; static anchors get v = 0. MLN on (v, Δt) as for the plan; the decoder refines the residual. The temporal attention then sees aligned anchors.
- **P4, object anchors (tube anchors):** up to N of the 600 slots become the kept tokens' anchors, with points in the token's box frame and the box at frame t as their reference frame. The anchor index is then the object's ID in every frame, and the points move with the box. Largest change: the trunk is retrained beyond its 2e-6 learning rate.
- Velocity sources at test time stay camera-only: the tokens' velocity head, their future boxes' finite differences, or (new) box targets in past frames so the tokens learn their velocity from a detected track. GT boxes only in the P0 oracles, as on 10 Nov.
- Caution: design 7 found the speed the tokens read from the images, not how a speed becomes boxes, to be the limit. P0 measures that before P2-P4 are built.

**Recommended order:** M0–M3 with the copy-t0 baselines (about a day with hand-computed tests and the mutation check), then P0, then P2 or P3, depending on P0's ceiling. M4 when P2-P4 need box diagnostics. Waiting for the user.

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
| `tools/panoptic/panoptic_metrics.py` | `PanopticForecastEvaluator`. **PQ/SQ/RQ** per class and horizon: IoU > 0.5, void ignored, and predictions that are mostly void not counted as false positives. **VPQ** over each sequence (FIERY: an ID switch counts as one FP plus one FN). **AP** at IoU 0.1/0.2/0.3, class-agnostic by default (LighTROcc). **ID switches**. **OccSTQ** (added 31 Oct; TrackOcc's metric, after STEP's STQ): no IoU cutoff and no matching, see the entry of 31 Oct in section 4 |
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
- **Val-like training test (31 Oct, the user's choice after r6; `tools/panoptic/analysis/val_folds.py`, `configs/panoptic/ablations/vf0_refiner_valfold0.py`, `vf1_refiner_valfold1.py`, `vfc_refiner_trainctrl.py`, `work_dirs/queues/valfold.sh`, `work_dirs/valfold/`):**
  - **Question:** does the refiner do better on val when it trains on trunk outputs as unseen as at test time? Trained on train scenes, it meets forecasts of about 53 trunk mIoU in training and 27-31 at test (the train-vs-val section above).
  - **Folds:** val split in two by drive (nuScenes log), as nuScenes splits train from val (no log is in both). Logs go largest first to the half with fewer samples.
    - **Fold 0:** 3,048 samples, 76 scenes, 9 logs (Boston 49 scenes, Queenstown 23, One North 4).
    - **Fold 1:** 2,971 samples, 74 scenes, 9 logs (One North 31, Boston 28, Holland Village 15).
    - **Conservative:** each fold meets a location at test that it never trained on (Queenstown, Holland Village).
  - **Runs (r1's recipe: the image-free refiner, trunk and head frozen, 6 epochs; GPUs 1 and 2 at batch 2):**
    - **vf0:** trained on fold 0, scored on fold 1.
    - **vf1:** trained on fold 1, scored on fold 0.
    - **vfc, the control:** trained on 75 random train scenes (3,012 samples, 31 logs, all four locations), scored on both folds. Same data size as a fold, with the trunk's clean training outputs; it is also more varied than a fold.
    - **Reference:** r1 (25% of train, 7,034 samples over all 700 scenes, batch 3), its saved full val scored per fold.
  - **What decides it:**
    - **vf against vfc on the same fold, at the same data size:** if vf wins clearly on both folds, the trunk's clean training outputs hold the refiner back, and training on degraded inputs is the next build.
    - **If vf also beats r1,** with less than half its data from 75 scenes, the case is strong.
    - **A diagnostic only:** models trained on val are never reported.
  - **Timing:** vf0 trained 10:58-12:25 (1,524 steps per epoch, 0.74 s per step, 4.6 GB), vf1 12:25-13:58 (1,486 steps, 0.57 s per step). vf0's fold-1 sweep ends about 14:20; vfc then trains beside vf1's fold-0 sweep, and vfc's two sweeps follow (about 18:20); the CPU scoring after them ends about 19:00. r1's per-fold scores were computed early, beside the sweeps (`work_dirs/queues/valfold_r1_early.sh`).
  - **Epoch scores:** vf0's and vfc's are on fold 1's first 300 samples. These are val's first 300 (scenes 0268-0275 are all in fold 1), so they compare directly with r1-r6's epoch scores; vf1's are on fold 0's first 300 (scenes 0035-0039 and 0092-0095). `train_watch.sh` skips the last epoch's score: epoch 6 is scored on the whole held-out fold.
    - **vf0, vfc and r1 on the same samples** (vf0 / vfc / r1 in each cell; all at 0 s except VPQ; the trunk's mIoU is 27.0). The samples are One North scenes, a location vf0 trained on in only 4 scenes (160 samples):

      | Epoch | VPQ | Object PQ | Stuff PQ | mIoU | IoU |
      |---|---|---|---|---|---|
      | 1 | 2.9 / 4.0 / 4.1 | 4.5 / 5.8 / 6.0 | 28.2 / 31.5 / 31.9 | 26.2 / 29.5 / 30.6 | 63.4 / 64.4 / 65.0 |
      | 2 | 3.4 / 5.5 / 4.7 | 4.8 / 8.1 / 7.1 | 28.5 / 32.4 / 32.8 | 27.7 / 31.4 / 31.8 | 64.1 / 64.7 / 66.1 |
      | 3 | 3.9 / 5.9 / 4.9 | 5.9 / 8.5 / 7.2 | 28.0 / 33.0 / 33.5 | 28.2 / 32.0 / 32.1 | 64.7 / 65.0 / 66.5 |
      | 4 | 3.9 / 6.0 / 5.7 | 6.0 / 8.4 / 8.0 | 28.3 / 33.1 / 33.3 | 28.9 / 32.0 / 32.8 | 64.4 / 64.9 / 66.8 |
      | 5 | 4.1 / 6.1 / 5.6 | 6.5 / 8.7 / 8.3 | 28.5 / 33.3 / 33.5 | 28.4 / 32.3 / 32.9 | 63.5 / 64.9 / 66.8 |

      - **vfc beats vf0 at every epoch, by 1.1-2.1 VPQ**, at the same data size. The gap is in objects (+2.2 object PQ at epoch 5) and in semantics (stuff PQ +4.8, mIoU +3.9).
      - **vfc matches r1** with less than half its samples: VPQ above r1's from epoch 2 on; at epoch 5, mIoU and stuff PQ within 0.6 and IoU 1.9 lower.
    - **vf1, on fold 0's first 300 samples** (no r1 epoch scores on these; the trunk's mIoU is 37.0, IoU about 80, an easy set): VPQ 2.8 / 3.8 / 3.8 / 4.2 / 4.8, object PQ 4.4 / 6.2 / 6.3 / 7.0 / 8.1, stuff PQ 47.4 / 52.5 / 51.0 / 51.6 / 52.3, mIoU 32.8 / 36.8 / 36.2 / 36.7 / 37.1, IoU 80.4 / 81.6 / 81.9 / 81.9 / 82.3 at 0 s (epochs 1-5). Its mIoU only reaches the trunk's by epoch 5.
  - **Fold scores** (`eval_panoptic.py` on the saved outputs, `work_dirs/valfold/<model>_fold<f>.log`; the main and best models' from their saved full val, `work_dirs/queues/valfold_refs.sh`). Object and stuff PQ at 0 s:

    | Refiner's training data | Fold 0 VPQ | Fold 0 object / stuff PQ | Fold 1 VPQ | Fold 1 object / stuff PQ |
    |---|---|---|---|---|
    | None (main model, S2 + MLN) | 7.1 | 9.4 / 29.5 | 6.1 | 8.6 / 22.9 |
    | vf0: val fold 0 (3,048 samples, 76 scenes) | - | - | **6.0** | 8.2 / 29.2 |
    | vf1: val fold 1 (2,971, 74 scenes) | **6.8** | 8.7 / 35.0 | - | - |
    | vfc: train (3,012, 75 scenes) | **8.8** | 11.6 / 40.0 | **8.6** | 11.6 / 31.9 |
    | r1: 25% of train (7,034, 700 scenes) | 9.7 | 13.0 / 41.9 | 9.5 | 12.7 / 33.5 |
    | Best model: all of train | 10.4 | 13.7 / 42.6 | 10.0 | 13.6 / 34.1 |

    - **Neither val-trained refiner beats no refiner:**
      - **vf0 on fold 1:** 6.0 against 6.1. It learned stuff (+6.3 stuff PQ; mIoU 30.8 against the trunk's 30.2, IoU 64.6), but its objects are slightly worse (found 15.6%, bloated 8.8% at 0 s).
      - **vf1 on fold 0:** 6.8 against 7.1. The same pattern: stuff PQ +5.5, object PQ -0.7 (found 18.7%, bloated 9.3%; mIoU 32.6 against the trunk's 32.4, IoU 68.3).
      - **r1's refiner, for comparison,** adds 2.6 and 3.4 VPQ on the two folds.
    - **The folds are alike for the refiners** (r1 9.7 / 9.5, best 10.4 / 10.0); fold 1 is harder for the main model (6.1 against 7.1) and for stuff.
    - **Per location** (`val_folds.py --by-location`, `work_dirs/queues/valfold_locations.sh`, table in `work_dirs/valfold/locations.log`): fold 0 holds Boston (1,960 samples, 49 scenes), Queenstown (928, 23) and One North (160, 4); fold 1 holds One North (1,239, 31), Boston (1,130, 28) and Holland Village (602, 15). Boston is where vf and vfc both trained on many scenes, so it is the fair comparison. The main model scores only VPQ 1.9 (stuff PQ 10.9) on Holland Village.
      - **The method is location agnostic** (no location input, one model everywhere; the user, 31 Oct), so these slices only check this split, and the verdict rests on whole folds.
      - **Val's Holland Village is a single drive, and all 15 of its scenes are at night** (val's only night scenes; Boston has 8 drives, One North 6, Queenstown 3). No drive-level split can put it in both folds, and its "location" effect is a lighting effect.
      - **VPQ per location** (vf: the refiner trained on the other fold):

        | Fold, location | Main | vf | vfc | r1 | Best |
        |---|---|---|---|---|---|
        | 0, Boston (49 scenes) | 8.4 | 8.1 | **10.2** | 11.2 | 12.1 |
        | 0, One North (4) | 6.8 | 5.5 | **7.8** | 9.2 | 9.8 |
        | 0, Queenstown (23) | 2.3 | 2.0 | **3.1** | 3.6 | 3.7 |
        | 1, Boston (28) | 7.6 | 7.8 | **10.3** | 11.6 | 12.2 |
        | 1, One North (31) | 4.0 | 3.5 | **5.5** | 6.2 | 6.6 |
        | 1, Holland Village (15, night) | 1.9 | 1.7 | **2.9** | 3.3 | 3.4 |

  - **Verdict: negative.**
    - **The control wins everywhere:** vfc beats the val-trained refiners by 2.0 and 2.6 VPQ on the whole folds and in every location. That includes Boston, where both trained on many scenes (+2.1, +2.5), so the locations a fold never saw do not explain it.
    - **Mechanism:** trained on the trunk's unseen outputs, the refiner learns stuff (stuff PQ 35.0 / 29.2 against the main model's 29.5 / 22.9) but not objects. On its clean training outputs it learns both (object PQ 11.6 on each fold, against 8.7 / 8.2).
    - **So the train-vs-val gap does not hold the refiner back through its inputs,** and training on degraded trunk outputs is not the next build.
    - **More data still helps:** with 43% of r1's samples, vfc is 0.9 VPQ below r1, and the best model (all of train) is 0.5-0.7 above r1.
- **OccSTQ, a metric with no IoU cutoff (31 Oct, the user asked for one; `tools/panoptic/panoptic_metrics.py`, 4 new tests in `test_panoptic_metrics.py`, `work_dirs/queues/occstq_main.sh`, `work_dirs/baselines/stq_<model>/`):**
  - **Why:** PQ and VPQ count a segment only above IoU 0.5, so an object at IoU 0.49 scores as a miss plus a false positive, and one at 0.51 as a hit.
  - **Definition** (TrackOcc, Chen et al. 2025, arXiv 2503.08471, eq. 4-5; after STQ, STEP, Weber et al. 2021, arXiv 2102.11859):
    - **OccAQ:** for every label track g, sum over the predicted tracks p it overlaps of TPA(p, g) × IoU(p, g), divided by g's size, then averaged over all label tracks. TPA counts the voxels p and g share over the whole forecast, and IoU uses the whole tracks. So partial overlaps earn partial credit, a split or an ID switch costs in proportion, and bloat lowers the IoU.
    - **Tracks:** thing voxels with an ID, whatever their class; a wrong class only costs OccSQ. Predictions on label void are dropped, and thing voxels without a predicted ID belong to no track.
    - **OccSQ:** mIoU over classes 0-16, as Occ3D's. **OccSTQ** = √(OccAQ × OccSQ).
    - **Here:** a "sequence" is one sample's forecast (its frames inside the scene), as for VPQ, and only `mask_camera` voxels count. Per horizon, both use that frame alone.
  - **Checks:** the labels against themselves give 100 on every term (100 samples); the best model's OccSQ per horizon is its mIoU to the decimal (36.6 / 32.9 / 30.1 / 27.6). The 4 new tests cover a halved car (VPQ 0, OccAQ 0.25), an ID switch (costs only over the sequence), void and class errors; all 34 metric tests pass.
  - **Full val** (saved outputs; OccAQ and OccSQ at 0 / 1 / 2 / 3 s, then over whole forecasts):

    | Model | VPQ | OccSTQ | OccAQ | OccSQ | OccAQ per horizon | OccSQ per horizon |
    |---|---|---|---|---|---|---|
    | Main model (S2 + MLN) | 6.5 | 16.1 | 9.6 | 27.1 | 15.5 / 12.3 / 10.2 / 8.6 | 31.3 / 27.9 / 25.4 / 23.2 |
    | TrackOcc head (A8) | 6.4 | 16.1 | 9.5 | 27.1 | 15.7 / 12.3 / 10.3 / 8.7 | 31.2 / 27.9 / 25.4 / 23.2 |
    | r1 (refiner, 25% of train) | 9.5 | 19.9 | 12.5 | 31.6 | 19.7 / 15.8 / 13.3 / 11.2 | 36.2 / 32.6 / 29.9 / 27.4 |
    | Best model (refiner, all of train) | 10.2 | 20.4 | 13.0 | 31.9 | 20.4 / 16.5 / 13.8 / 11.7 | 36.6 / 32.9 / 30.1 / 27.6 |

    - **Same ranking as VPQ**, and the main model and TrackOcc tie on both.
    - **The refiner's gain is real association, not only segments crossing IoU 0.5:** it lifts OccAQ by 35% (9.6 → 13.0) against VPQ's 57% (6.5 → 10.2).
    - **From now on** `eval_panoptic.py` prints OccAQ and OccSQ per horizon and an OccSTQ line, and writes them to the JSON.
- **Visualization with Rerun (31 Oct, the user asked; `tools/panoptic/vis_rerun.py`, `work_dirs/vis_rerun/`):**
  - **Environment:** its own venv, `/home/alkhashe/envs/rerun` (Python 3.14, rerun-sdk 0.41.0, numpy, pillow), so the training environment is untouched. It reads the saved outputs, the labels and the camera images; no GPU.
  - **Layout:** one .rrd per scene, timeline `sample` (the keyframes, 2 Hz).
    - **Tabs:** one per horizon (0 / 1 / 2 / 3 s), each with a 3D view of the labels, the main model and the best model, plus the six current camera images.
    - **Frame:** voxels are drawn in the current ego frame; each future frame is moved by the ego motion, so the static scene stays put and a white box shows where the ego will be.
    - **Voxels:** only `mask_camera` voxels, as scored, drawn with Rerun's `VoxelGridMap`.
    - **Colours:** stuff in muted Occ3D colours, things by object. A predicted instance takes the colour of the label object it mostly overlaps over the forecast (at least 30% of its voxels); white means it matches none, dark grey a thing voxel without an ID.
    - **Hidden at first:** `classes` (things in class colours); `ids` labels every instance.
  - **Scenes:** recorded at every keyframe, 60-88 MB each:
    - scene-0268 (One North, val's first);
    - scene-0105 (Boston, dense parking);
    - scene-0913 (Boston, rain);
    - scene-0916 (Queenstown, parking lot, many pedestrians);
    - scene-1073 (Holland Village, night).
  - **Other scenes:** `/home/alkhashe/envs/rerun/bin/python tools/panoptic/vis_rerun.py --scenes <scene> [--every 2]`.
  - **Viewing:**
    - **On the server, in a browser:** `/home/alkhashe/envs/rerun/bin/rerun --serve-web --bind 127.0.0.1 --web-viewer-port 9090 --port 9876 work_dirs/vis_rerun/*.rrd`, with ports 9090 and 9876 forwarded, then http://127.0.0.1:9090?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Fproxy.
    - **Locally:** copy the files and run `rerun <file>.rrd` with `pip install rerun-sdk==0.41.0`. The version must match the files.
- **Three end-to-end designs (31 Oct, the user asked for three architectures that run end to end, with SparseWorld-TC as the main inspiration):**
  - **Shared base:**
    - The released trunk, with the voxel refiner inside the model and trained with it. The refiner's losses reach the trunk only through the anchor features (`VoxelRefiner(trunk_grad_inputs=('feat',))`).
    - The trunk trains at S3's rates (forecaster and neck 2e-6, sampling offsets 1e-6, backbone frozen) and keeps its own losses. The watchdog stops a run whose trunk mIoU at 0 s falls below 25 (300 samples).
    - No hand-tuned post-processing on the designs' own outputs.
  - **Design 1, SW-PanoDense (top-down):** tube queries whose memory is the refiner's BEV features instead of the trunk's anchors (v1's diagnosis), with masks on the refined voxels.
  - **Design 2, SW-PanoField (bottom-up):** FIERY's centre heatmap, offsets and backward flow (plus a thing class per column) on the refiner's BEV features, with no queries and no matching.
  - **Design 3, SW-PanoObjects (object-centric):**
    - Box tokens in their own decoder sample the images per object (`sampling_4d`), forecast their boxes to 3 s under the ego plan, and claim the refined thing voxels through soft box-shaped masks.
    - The token's class replaces the voxels'. nuScenes boxes serve as targets only.
    - Only if classes are still the largest gap after designs 1-2.
  - **Order and gates:**
    - Step 0, r1's recipe trained jointly, measures what joint training alone adds.
    - Design 2, then design 1, each at 25% for 6 epochs. Gate: full-val VPQ > 9.5 and OccSTQ > 19.9 (r1's). The winner then runs on all the data against the best model (10.2 / 20.4).
  - **Code (31 Oct):**
    - **Refiner:** `VoxelRefiner` gets `trunk_grad_inputs` (default: everything detached, as before) and `as_refined`.
    - **Wrapper:** `SparseWorldPanoptic.forward_train` runs a trainable refiner once for its own losses and those of a head on its voxels. That head's gradients reach it.
    - **Design 2:** `models/panoptic/instance_field_head.py` (`InstanceFieldHead`) and `field_targets` in `models/panoptic/targets.py`.
      - Targets: CenterNet heatmaps with the footprint's radius, each column's owner object, centres and classes from `labels.npz`.
      - Flows across frames with `fut2cur`, the previous frame's features warped into each frame's columns.
      - Inference: 3 × 3 peaks; votes within `vote_dist`; Hungarian matching of the flowed centres within `match_dist`; one class per ID.
    - **Design 1:** `models/panoptic/dense_tube_head.py` (`DenseTubeHead`, a `VoxelMaskHead`).
      - The memory is the refiner's BEV features pooled 4 × 4 into 2,500 tokens per frame. Each token sits at its columns' occupancy-weighted height and carries their class probabilities.
      - The decoder, matching and losses are `TubeQueryHead`'s, unchanged.
    - **Configs** (all 25%, 6 epochs, from S2 + MLN's weights, refiner from scratch):
      - `configs/panoptic/ablations/e2e0_refiner_joint.py` (step 0);
      - `f1_instance_fields.py` (design 2; field losses ramp in over 2,000 steps);
      - `d1_dense_tubes.py` (design 1; the head starts from S2 + MLN's at 1e-4, ramp 2,000).
    - **Tests:**
      - `tests/test_instance_field_head.py` (6): targets; perfect fields give the label IDs, kept over time under ego motion, none on road; perfect fields have no offset or flow loss; training lowers the losses and reaches the refiner's features; the warp; the focal loss.
      - `tests/test_dense_tube_head.py` (3): token geometry and classes; gradients reach the refiner's features; overfit with one ID per object over time.
      - 2 more in `tests/test_voxel_refiner.py` (gradient routing; one pass gives the same losses).
      - All 28 in these files pass.
  - **Smoke tests** (`tools/panoptic/analysis/smoke.py`, real samples, one TITAN RTX):
    - Step 0: 1.2-1.3 s per step, 9.5 GB.
    - Design 2: 1.3-1.6 s, 10.6 GB.
    - Design 1: 3-5 s beside design 2's training, 11.1 GB.
    - Losses are finite, and gradients reach the trunk, the refiner and the heads.
  - **Runs** (`work_dirs/queues/e2e_f1_e2e0.sh`, then `e2e_d1.sh`; GPUs 1 and 2, batch 2, 3,517 steps per epoch):
    - Design 2 since 17:16 (1.3 s per step from epoch 2, training ends about 01:05), then step 0, then design 1.
    - Each is scored on full val after its training (`infer_sweep.py --save-dir`, then `eval_panoptic.py` for VPQ and OccSTQ).
    - **Design 2, epoch 1 (300 samples, against r1's epoch 1):**
      - VPQ 4.9 against 4.1; r1 reached 4.9 only at epoch 3. Object PQ 8.2 / 5.6 / 3.7 / 3.3 against 6.0 / 4.0 / 3.2 / 2.9; at 0 s that is r1's level after epochs 4-6 (8.0-8.3).
      - Stuff PQ is lower at every horizon (30.6 against 31.9 at 0 s). IoU is about equal (64.8 against 65.0), and the mIoU after the head's classes is higher (31.4 against 30.6).
      - Not like for like: f1 inherits the occupancy threshold r1 was tuned to on 28 Oct (0.4), while r1's epoch scores (27 Oct) used 0.5. The gate compares both at 0.4 on full val, where r1 also has its tuned ID growth and trimming.
      - The trunk is unchanged: mIoU 27.0 / 23.8 / 21.7 / 19.9 against the released 27.0 / 23.8 / 21.6 / 19.8.
    - **Design 2, epochs 2-5 (300 samples):** VPQ 4.8 / 5.4 / 5.6 / 5.5 (r1 at 0.5: 4.7 / 4.9 / 5.7 / 5.6); trunk mIoU at 0 s 26.9-27.0 throughout. Training ended 1 Nov 01:02.
  - **Design 2 on full val (1 Nov; `work_dirs/f1-instance-fields/fullval.log`, `metrics.log`): VPQ 8.5 and OccSTQ 18.2, below the gate (r1's 9.5 / 19.9).**

    | Full val | VPQ | OccSTQ (AQ / SQ) | Object PQ 0 / 1 / 2 / 3 s | AP 0 / 1 / 2 / 3 s | Stuff PQ 0 s | mIoU 0 s | IoU 0 s | ID switches |
    |---|---|---|---|---|---|---|---|---|
    | r1 as trained | 8.2 | | 11.2 / 8.5 / 6.8 / 5.4 | 33.7 / 25.4 / 19.7 / 16.0 | 37.3 | 35.7 | 69.2 | 99 |
    | r1, tuned options (the gate) | 9.5 | 19.9 (12.5 / 31.6) | 12.8 / 9.9 / 8.2 / 6.5 | 35.7 / 27.9 / 22.0 / 17.7 | 37.7 | 36.2 | 68.6 | 173 (0.1%) |
    | **Design 2**, no instance post-processing | 8.5 | 18.2 (10.8 / 30.7) | 12.0 / 9.0 / 7.5 / 6.0 | **38.0 / 30.5 / 25.0 / 20.7** | 35.8 | 35.0 | 68.1 | 3869 (2.4%) |
    | Best model (all data, tuned) | 10.2 | 20.4 (13.0 / 31.9) | 13.6 / 10.6 / 8.7 / 7.1 | 36.3 / 28.3 / 22.3 / 18.5 | 38.3 | 36.6 | 68.9 | 184 (0.1%) |

    - **Detection:** the highest AP of any model at every horizon, +2.3 to +3.0 over r1 and +1.7 to +2.7 over the best model with a quarter of its data. The fields rank objects best; they lose at PQ's fixed operating point.
    - **At 0 s:** it finds 22.5% of the objects (r1 21.9%) with less bloat (7.8% against 9.1%), but more are unclaimed (6.5% against 5.1%) or partial (5.6% against 5.1%), and it makes more false positives on objects (15.1 against 12.9 per 100 objects; off objects 26.2 against 27.1).
    - **IDs over time:** 2.4% of the true tracks switch ID, against 0.1%. Matching the flowed centres frame to frame loses IDs that tube queries keep by construction. This costs OccAQ (10.8 against 12.5) more than VPQ: design 2's VPQ is 0.1 below the mean of its per-frame object PQ, r1's 0.15 above, so the switches cost about 0.3 VPQ and the per-frame gap the rest.
    - **Stuff:** stuff PQ 35.8 against 37.7 and mIoU 35.0 against 36.2 at 0 s. The refiner trained with the field losses is worse at stuff: step 0, the same joint training without them, scores 32.8-34.2 stuff PQ at epochs 1-4 on the 300 samples, against design 2's 30.6-32.8 at the same threshold.
    - **Trunk:** unchanged on full val (mIoU 31.2 / 27.8 / 25.3 / 23.1, the released numbers to the decimal). At S3's rates, joint training moves it too little to matter either way.
    - **Against r1 as trained** (8.2), design 2 is ahead without any instance post-processing. r1's 9.5 comes from options tuned on the first 1000 val samples, so design 2's options get the same budget (`work_dirs/queues/f1_opts.sh`, `opts_sweep.log`: centre threshold 0.2-0.5, voting within 3 m, matching within 4 m).
    - **Its options (first 1000 val samples, one pass): the trained ones are the best.**
      - VPQ 6.0 as trained; r1 on the same samples scores 5.5 as trained and 6.7 tuned.
      - Centre threshold 0.2 / 0.4 / 0.5: VPQ 5.5 / 5.4 / 4.4. Voting within 3 m: 5.9. Matching within 4 m: 6.0. All three changed: 5.2.
      - The optimum at 0.3 is sharp. At 0.4 the unclaimed objects at 0 s rise from 4.7% to 18.7%; at 0.2 the off-object false positives rise from 25.1 to 45.0 per 100 objects. True centres and false peaks have overlapping heat.
      - Matching within 4 m barely changes the ID switches (376 to 363), so they are not the radius's doing. More likely, centres missed in one frame start a new ID when they return.
    - **Its voxels (`misses.log`, `ub.log`, `ub_relabel.log`):**
      - Coverable at 0 s: 47.7% of the objects against r1's 49.3% (cars 64.9% against 67.6%), with fewer of a wrong class (3.3% against 4.1%).
      - Perfect-head ceiling 29.0 against r1's 30.6 (best model 32.5); with the true classes too, 51.3 (best model 57.1).
      - So its refiner forecasts fewer of the objects as well as worse stuff. Step 0's full val will show whether the field losses or the joint training cost the voxels.
    - **Verdict:** it misses the gate by 1.0 VPQ and 1.7 OccSTQ, and its own options cannot close it. It loses on the refiner's voxels (1.6 points of coverable objects and of the ceiling, 1.9 of stuff PQ) and on ID switches (about 0.3 VPQ), and it has the best detection (AP) of any model. A second version would keep the field losses out of the refiner (or scale them down) and carry IDs over missed frames. It waits for the GPUs until design 1 has trained.
  - **Step 0 on full val (1 Nov; `work_dirs/e2e0-refiner-joint/`): VPQ 9.5 and OccSTQ 20.1 (OccAQ 12.7, OccSQ 31.8). It meets its gate, but joint training alone adds nothing over r1.**
    - Object PQ 12.7 / 9.8 / 8.2 / 6.6, AP 35.8 / 28.0 / 22.0 / 18.1, stuff PQ 37.9, mIoU 36.4 / 32.8 / 30.0 / 27.4, IoU 69.0 / 67.8 / 66.4 / 64.5, 170 ID switches. r1 is within 0.4 everywhere.
    - The trunk is unchanged (mIoU 31.2 / 27.8 / 25.3 / 23.1). On 300 samples (with r1's tuned options): VPQ 4.1 / 5.7 / 6.3 / 6.2 / 6.3 after epochs 1-5, trunk mIoU 26.9-27.0.
    - So design 2's losses in voxels and stuff (stuff PQ 2.1 and mIoU 1.4 below step 0 at 0 s) come from the field losses in the refiner, not from training jointly.
    - **Voxels and ceilings against r1 and design 2** (`misses.log`, `ub.log`, `ladder.log` in each run's directory; `work_dirs/queues/e2e0_analyse.sh`, `ladder_f1_e2e0.sh`):

      | Full val | Real head | Perfect grouping | Perfect grouping and classes | ub (no false-positive voxels) | Coverable at 0 / 3 s |
      |---|---|---|---|---|---|
      | r1 | 9.5 | 14.4 | 31.8 | 30.6 | 49.3 / 31.9% |
      | Step 0 | 9.5 | 15.1 | 33.0 | 31.7 | 50.5 / 33.0% |
      | Design 2 | 8.5 | 13.0 | 29.4 | 29.0 | 47.7 / 30.6% |
      | Design 1 (d2, 2 Nov) | 7.9 | 15.0 | 32.3 | 32.3 | 51.9 / 34.2% |
      | Design 3 (o2b, 3 Nov) | 8.1 | 14.8 | 30.1 | 37.5 | 56.3 / 36.3% |
      | Best model (all data) | 10.2 | 16.0 | 34.5 | 32.5 | |

      - The rungs are those of the ladder above: perfect grouping is `--shell 1.8 --fp-segments`, then `--relabel` on top. r1's were measured on its 9.1 output; its voxels and classes are the same at 9.5.
      - **Joint training improves the voxels:** 1.2 more points of coverable objects at 0 s and 1.1 at 3 s (cars 69.0% against 67.6%), and every ceiling 0.7-1.2 higher. That is about half-way from r1 to the all-data refiner, with a quarter of its data. S2 + MLN's head with r1's tuned options does not turn this into VPQ.
      - **Design 2's field losses cost the refiner** 2.8 points of coverable objects and 2.1 of perfect-grouping VPQ against step 0. Its grouping reaches 65% of its perfect-grouping VPQ, as r1's tuned rules do (66%; step 0 63%, best model 64%). The fields group as well as the tuned rules, but no better.
      - **The class rung is still the largest for every model** (+16.4 to +18.5). Most of it is objects forecast as stuff: 18.3% of the objects at 0 s, against 3.3-4.1% given a wrong object class. Under the plan's rule, that keeps design 3 in play after design 1.
  - **Design 1 (d1) was stopped in epoch 3 (1 Nov 12:45): its head's mask losses crowd out the refiner's own.**
    - 300 samples after epochs 1 and 2: VPQ 0.3 and 2.0, IoU 51.0 and 57.0, stuff PQ 20.5 and 22.4. Step 0: VPQ 4.1 and 5.7, IoU 65.3 and 65.8, stuff PQ 32.8 and 33.3.
    - In training, the refiner's occupancy loss stays at 0.21-0.24 (step 0: 0.11 by the end of epoch 1) and its class loss at 0.29-0.33 (0.13-0.16); the gradient norm is 97-121 against 6.
    - The trunk's own mIoU rose to 27.5 / 24.1 / 22.0 / 20.3 from 27.0 / 23.8 / 21.6 / 19.8. Its only new gradient is the head's, through the refiner's anchor-feature input.
    - **Rerun as d2** (`configs/panoptic/ablations/d2_dense_tubes_detached.py`, `work_dirs/queues/e2e_d2.sh`, from 12:47) with `refiner_grad=0`. That is new: the head's share of the gradient into the refiner (`VoxelRefiner.as_refined(grad=)`, tested in `tests/test_voxel_refiner.py`). The refiner then trains as in step 0, and the head learns on its features.
    - **d2, first steps and epoch 1:**
      - The refiner's losses now track step 0's: at step 500, occupancy 0.177 and class 0.306 against 0.166 and 0.276 (d1: 0.239 and 0.515). 1.4 s per step, 12.3 GB.
      - 300 samples after epoch 1: VPQ 3.9, IoU 65.3 (step 0 65.3, d1 51.0), object PQ 5.2 / 4.2 / 3.4 / 3.1, stuff PQ 31.9 (step 0 32.8), trunk mIoU 27.0. Step 0 scores VPQ 4.1 here and design 2 4.9.
      - 300 samples after epochs 1-5: VPQ 3.9 / 5.0 / 5.2 / 6.1 / 5.8 (step 0 4.1 / 5.7 / 6.3 / 6.2 / 6.3), IoU 65.3-66.4, stuff PQ 31.9-34.3, trunk mIoU 27.0 throughout. Training ended at 21:25.
  - **Design 1 (d2) on full val (1 Nov; `work_dirs/d2-dense-tubes-detached/`): VPQ 7.9 and OccSTQ 20.1 (OccAQ 12.9, OccSQ 31.5). It misses the VPQ gate by 1.6 and meets the OccSTQ gate.**
    - Object PQ 10.7 / 8.3 / 6.7 / 5.5 (step 0 12.7 / 9.8 / 8.2 / 6.6), AP 33.9 / 27.1 / 22.1 / 18.2 (35.8 / 28.0 / 22.0 / 18.1), stuff PQ 37.7 (37.9), 400 ID switches (0.2%; step 0 170).
    - **The voxels are step 0's:** mIoU 36.1 / 32.5 / 29.8 / 27.3 and IoU 68.8 / 67.7 / 66.3 / 64.5, within 0.3 of step 0's. With the refiner detached, it trains as in step 0. The trunk is unchanged (31.2 / 27.8 / 25.3 / 23.1).
    - **So the 1.6 VPQ is the head's, against S2 + MLN's head with r1's tuned options on the same kind of voxels.** At 0 s it finds fewer objects (19.0% against 21.9%), with more bloat (12.1% against 10.0%) and more splits (4.0% against 2.5%), but fewer unclaimed (3.9% against 5.5%). It makes many more false positives: 16.7 on objects and 44.8 off them per 100 objects, against 12.3 and 27.9.
    - **OccSTQ does not see the loss:** its association (OccAQ 12.9) is slightly above step 0's (12.7). OccSTQ weighs each segment by its voxels, so small false segments cost little, while VPQ counts each one in full. At 2-3 s the AP equals step 0's (22.1 / 18.2 against 22.0 / 18.1); the loss is at 0-1 s.
    - **Its options (first 1000 val samples; `work_dirs/queues/d2_opts.sh`, `opts_sweep_a.log`, `opts_sweep_b.log`): none helps.** VPQ 5.7 as trained. A score threshold of 0.4-0.7, `merge='semantic'`, mask threshold 0.6, overlap 0.6, `veto_refused` and no `fill_holes` give 5.7-5.9 (r1 tuned 6.7 and design 2 6.0 on the same samples). The off-object false positives fall at most from 41.3 to 36.4 per 100 objects (overlap 0.6), at the cost of more unclaimed objects.
    - **Its voxels and ceilings (`misses.log`, `ladder.log`; `work_dirs/queues/d2_analyse.sh`; in the table above):**
      - Coverable at 0 / 3 s: 51.9 / 34.2% (step 0 50.5 / 33.0%), with fewer objects forecast as stuff (17.5% against 18.3%). The queries' classes take back some of the voxels the refiner calls stuff.
      - Perfect-head ceiling 32.3 (step 0 31.7), 55.8 with the true classes. Perfect grouping 15.0 (step 0 15.1), and 32.3 with perfect classes on top (33.0).
    - **Verdict:** design 1 fails the gate by 1.6 VPQ. Its voxels and ceilings are step 0's, but its masks reach 53% of the perfect-grouping VPQ, against 63% for r1's tuned rules on step 0's voxels and 65% for design 2's fields. It loses to false segments (44.8 off-object false positives per 100 objects against 27.9) and to fewer found objects, and its decoding options cannot help. The class rung is still the largest (+17.3).
  - **Design 2 again as f2 (queued 2 Nov 00:30; `configs/panoptic/ablations/f2_instance_fields_detached.py`, `work_dirs/queues/e2e_f2.sh`):** the fix that kept design 1's voxels at step 0's, plus IDs over missed centres.
    - `refiner_grad=0`, now also on `InstanceFieldHead`, so the refiner trains as in step 0. On step 0's voxels, f1's grouping efficiency (65% of perfect grouping) would give about 9.8 (0.65 × 15.1).
    - `max_gap` (new, `InstanceFieldHead.test_cfg`; tested in `tests/test_instance_field_head.py`): centres left without an ID by the frame-to-frame matching take those of objects last seen 2 to max_gap + 1 frames before, within `match_dist` of where their own flow, at constant velocity, puts them then. f2 uses `max_gap=1`; its full val also scores `max_gap=0` from the same pass.
    - Checked first on f1's checkpoint (`work_dirs/queues/f1_gap.sh`, `gap_sweep.log`, first 1000 val samples): `max_gap` 1 or 2 takes the ID switches from 375 to 357 and leaves VPQ at 6.0. Few switches come from centres missed in a frame, and few from the matching radius (4 m: 376 to 363). Most must come from the per-frame grouping giving an object's voxels to another centre, which no matching across frames can mend. f2 keeps `max_gap=1`: harmless, and the code path works on real data.
    - **First steps (from 01:10):** the refiner trains as in step 0, at step 500 occupancy 0.167 and class 0.271 against step 0's 0.166 and 0.276 (f1: 0.175 and 0.293); 11.0 GB. Beside o1 on GPU 1 a step took 2.57 s, twice f1's 1.30 (its two ranks wait for the shared GPU), so o1 pauses after its first epoch and resumes on GPU 2 when f2's training is over (`work_dirs/queues/o1_pause_resume.sh`): f2's training then ends about 09:15.
    - **Stopped by hand in epoch 4 (2 Nov 06:05): the detached fields are starved.** On 300 samples after epochs 1-3:

      | 300 samples | VPQ, epochs 1 / 2 / 3 | Object PQ at 0 / 3 s, epoch 3 | Stuff PQ, epoch 3 |
      |---|---|---|---|
      | Step 0 (S2 + MLN head, r1's rules) | 4.1 / 5.7 / 6.3 | 9.6 / 3.9 | 34.2 |
      | f1 (the fields shape the refiner) | 4.9 / 4.8 / 5.4 | 8.5 / 3.4 | 32.5 |
      | f2 (the fields detached) | 2.7 / 3.2 / 3.8 | 6.4 / 2.2 | 34.0 |

      - Detaching protects the stuff (34.0 against step 0's 34.2), but the objects fall well below f1's. The field head is two conv blocks, with a receptive field of about 2 m. In f1 the field losses made the refiner's whole U-Net the fields' backbone, at the voxels' expense. On detached features the small head cannot learn offsets to a car's centre (2 m and more) or a second's motion (up to about 10 m). Design 1's decoder has its own capacity, which is why detaching worked there (d1 to d2).
      - At f1's 300-sample level at best, f2 could not reach the gate, so it was stopped as d1 was (`stopped`; checkpoints of epochs 1-3 kept). The stop also brought o1's resume forward, to 06:02 on GPU 2.
  - **Design 2 probe: the fields with a decoder of their own on step 0's finished model (2 Nov; `configs/panoptic/ablations/f3p_fields_unet_probe.py`, `work_dirs/queues/f3p.sh`).**
    - `InstanceFieldHead(decoder='unet')` (new, `FieldUNet`): three levels (0.4, 0.8 and 1.6 m columns), a receptive field of about ±10 m. Tested on fixed features (`tests/test_instance_field_head.py`, 8 tests).
    - Trained alone on e2e0's epoch 6 (trunk and refiner frozen) on GPU 1, two samples per step, 25%, 4 epochs, then scored on the first 1000 val samples (r1 tuned 6.7, f1 6.0, d2 5.7).
    - **The question:** can the fields beat r1's tuned rules on step 0's voxels when they get the capacity f1 took from the refiner? If not, design 2 is done. If so, the end-to-end version follows (the same head trained with the trunk and the refiner, `refiner_grad=0`). o2 waits for the probe, so the two never share GPU 1.
    - **Result (first 1000 val samples, `sweep_1000.log`): VPQ 6.8, level with r1's tuned rules (6.7, on r1's voxels; on full val step 0's and r1's both score 9.5), 0.8 above f1 (6.0) and 1.1 above d2 (5.7).**
      - Object PQ 10.6 / 7.4 / 5.7 / 4.1, AP 28.6 / 21.4 / 16.3 / 12.5, stuff PQ 40.9 (the frozen refiner's), 495 ID switches (1.6%; f1 375 on the same samples).
      - The trained centre threshold (0.3) is again the best: 0.2 and 0.4 both give 6.2. At 0.2 the off-object false positives rise from 26.5 to 46.9 per 100 objects; at 0.4 the unclaimed objects at 0 s rise from 4.9% to 19.3%.
      - A decoder of their own lifts the detached fields from f2's starvation to the tuned rules' level, not past it. Its full val (`work_dirs/queues/f3p_fullval.sh`: `fullval.log`, `metrics.log`, `misses.log`) decides whether the end-to-end version is worth its 10 h on both GPUs.
    - **Full val (2 Nov): VPQ 9.5 and OccSTQ 19.5 (OccAQ 11.9, OccSQ 31.7). It ties step 0's VPQ and misses the OccSTQ gate (19.9) on its IDs over time.**
      - Frame by frame it is the best model so far: object PQ 13.4 / 10.2 / 8.4 / 6.8 (step 0 12.7 / 9.8 / 8.2 / 6.6), AP 39.5 / 31.6 / 25.7 / 21.5 (the highest of any model; step 0 35.8 at 0 s), found 23.9% at 0 s. Stuff PQ 37.9 and mIoU 36.2 are step 0's (the refiner is frozen).
      - IDs over time are its weakness: 4581 ID switches (2.8% of the true tracks, against step 0's 170) and OccAQ 11.9 against 12.7. The mean of its per-frame object PQ is 9.7, and its VPQ 9.5; the rules' VPQ is 0.17 above their mean.
      - So the end-to-end version (`refiner_grad=0`, so the same voxels) would at best repeat 9.5 / 19.5. It is not run until the fields carry IDs as well as the tube queries. A direction: each frame's columns vote for their object's centre at 0 s, instead of matching flowed centres frame to frame.

  - **Design 3, SW-PanoObjects, milestone 1: the detector alone (2 Nov; `models/panoptic/object_token_head.py`, `configs/panoptic/ablations/o1_object_tokens_det.py`, `work_dirs/queues/o1_det.sh`).** The class rung is still the largest after designs 1 and 2, so design 3 goes ahead under the plan's rule, detector first (gate: mAP ≥ 0.30 at 0 s).
    - **Targets** (`tools/panoptic/gen_object_targets.py`, new): each keyframe's nuScenes boxes of the 10 thing classes in its ego frame, placed as the label generator placed them and with the labels' per-scene IDs, written beside the labels as `boxes.npz` (34,149 keyframes, 1.13 M boxes). `LoadOccFromFile(with_boxes=True)` loads them per frame. On scene-0003, every labelled object has its box, and all of its voxels lie within 0.4 m of it (the label generator's fallback margin; 63.9% strictly inside).
    - **Head:**
      - 600 box tokens in 6 layers of SparseBEV's kind with their own weights; the trunk's layers are already SparseBEV's image sampling and adaptive mixing.
      - Each layer: self-attention, attention to the trunk's anchor features at 0 s (detached), image features at 4 × 8 learned points inside each box in the 8 input frames (each frame's points moved back along the box's velocity), adaptive mixing, a box update.
      - Losses: focal for the classes, L1 for the boxes (centre, log size, heading, velocity), with Hungarian matching at 0 s and auxiliary losses after every layer.
      - After the last layer, MLN on the ego plan gives each token's centre offset, heading and existence at 1, 2 and 3 s, supervised through the matched object's ID.
    - **Evaluation** (`tools/panoptic/eval_boxes.py`, new): nuScenes' detection mAP in the ego frame (BEV centre distance 0.5 / 1 / 2 / 4 m; class ranges cut to the 40 m grid; true boxes need a LiDAR or radar point), mATE, and the forecast centres' error at 1 / 2 / 3 s.
    - **Tests:** `tests/test_object_token_head.py` (5: box geometry, the feature layout, targets followed by ID into the future frames, zero loss for tokens holding the true boxes, a toy training that finds both boxes), `tools/panoptic/test_eval_boxes.py` (3, AP against hand-computed values).
    - **Smoke run on GPU:** only the head's 57.3 M parameters train; 0.55 s per step and 4.6 GB with one sample.
    - **Training since 2 Nov 00:55** on GPU 1 beside the sweeps and then f2: 25%, 6 epochs, one sample per step, lr 1e-4. The checkpoint's tube head is kept out of the tokens (`revise_keys`). Then mAP on the first 1000 val samples. In epoch 1 (0.73-0.86 s per step) the class loss fell from 2.2 to 0.6 and the box loss from 1.8 to 1.14, lower after each layer than the one before. Paused after epoch 1 for f2's speed and resumed alone on GPU 2 after f2's training (about 09:15 to 15:00).
    - **Result (first 1000 val samples, `eval_boxes.log`): mAP 24.4, below the gate (30), so o2 did not start (`work_dirs/queues/e2e_o2.skipped`).**
      - AP at 0.5 / 1 / 2 / 4 m: cars 1.7 / 17.8 / 51.0 / 73.0, pedestrians 0.3 / 10.9 / 34.1 / 56.7, buses 0.0 / 6.8 / 36.7 / 79.6. Construction vehicles are the lowest (mean 9.1). There are no trailers in range in these samples.
      - mATE 1.00 m. The forecast centres of the true positives at 2 m, followed by ID, are off by 1.35 / 1.86 / 2.39 m at 1 / 2 / 3 s.
      - **The centres are unbiased but loose.** The mean error is under 4 cm in x, y and z, and the median 0.84 m. Along the camera ray the median error grows from 0.40 m within 10 m to 0.70 m beyond 30 m; across it, it is 0.32-0.41 m at any range. Precision holds the AP down at 0.5 and 1 m, not a frame error. o1 trained on 1.5 epochs' worth of the full data, with a cosine schedule that ended at epoch 6.
      - **Does it see what the refiner misses?** On the same samples at 0 s, each true object gets its miss kind under step 0's full val (`forecast_misses.py`' rule), and the test is whether o1 has a box of its class (score ≥ 0.3) near its true centre:

        | o1's box within | Coverable (9313) | Near (5118) | Absent (3058) | Labelled stuff (4574) | Wrong class (558) |
        |---|---|---|---|---|---|
        | 0.5 m | 24% | 11% | 6% | 8% | 6% |
        | 1 m | 53% | 31% | 19% | 21% | 16% |
        | 2 m | 81% | 59% | 41% | 42% | 30% |

        - The tokens can claim back the labelled-stuff and wrong-class objects, because their voxels are in the forecast.
        - Within 2 m, o1 finds 42% of the labelled-stuff objects (pedestrians 55%, cones 46%, cars 27%); within 1 m, 21% (pedestrians 30%).
        - The box-shaped masks need about 1 m or better on a pedestrian, so localization limits what o2 could claim today.
      - **It overfits the 25% subset.** mAP 23.8 / 23.6 / 24.4 after epochs 4 / 5 / 6 (`eval_boxes_e4.log`, `eval_boxes_e5.log`; mATE 1.02 / 1.00 / 1.00 m). Meanwhile its training losses kept falling steeply: class 0.53 / 0.37 / 0.29 / 0.22 / 0.16 / 0.12 and box 1.08 / 0.85 / 0.75 / 0.67 / 0.61 / 0.56 over epochs 1-6.
      - So next comes pre-training on all the data, the plan's answer to detection's long schedules (o1b, below).
    - **Milestone 2, coded (`ObjectTokenHead(masks=True)`, `configs/panoptic/ablations/o2_object_tokens.py`):** the tokens claim the refined voxels and give them their classes.
      - A token's mask logit on a voxel is the agreement of its per-frame mask embedding with the voxel's (VoxelMaskHead's embedding), minus a Gaussian term shaped like its box at that frame, grown by a learned margin (0.4 m at the start). A box error shrinks the mask instead of losing the object.
      - Matched tokens learn their objects' labelled voxels in every frame (the IDs need no matching), on points drawn from those voxels (a quarter), from within 1.5 m of the box (half) and from anywhere (a quarter), over the camera-visible refined voxels. The boxes are only the masks' priors; they learn from their own losses.
      - At inference each refined occupied voxel, of any class, takes the kept token (score ≥ 0.3; existence ≥ 0.5 in a future frame) whose mask is the most confident (score × probability ≥ 0.5). The token's index is its ID in every frame and its class replaces the voxel's, so objects forecast as stuff can be claimed back.
      - Trained as step 0 (trunk at S3's rates, the refiner from scratch, 25%, 6 epochs) from o1's checkpoint (the S2 + MLN trunk and the tokens). `refiner_grad=0` and no gradient into the trunk's image features. The tokens train at 1e-4 and their sampling offsets at 1e-5: custom keys match by substring, the longest first, so step 0's `sampling_offset` key (0.005×, for the trunk) would otherwise take them too.
      - Tests (2 more, 7 in all): boxes moved into a frame by its transform; on a toy scene (a parked car, a moving car and a pedestrian on a road, the ego driving), masks learned from the true boxes give each object one ID in all four frames and leave the road unclaimed.
      - Queued (`work_dirs/queues/e2e_o2.sh`): it starts when o1 meets its gate (mAP ≥ 30 on the first 1000 val samples) and f2's queue has freed GPU 1, as step 0 and designs 1-2 (GPUs 1 and 2, batch 2, guard 25.0), then full val, eval_panoptic, the miss split and the ladder. Without the gate it stops (`e2e_o2.skipped`). A CPU smoke run is impossible (the trunk's loss and the refiner's voxelization are CUDA-only), so its first steps are the check.
  - **Design 3, the detector on all the data (o1b; `configs/panoptic/ablations/o1b_object_tokens_det_all.py`, `work_dirs/queues/o1b_all.sh`).**
    - o1's recipe from its epoch 6: 6 epochs on all the data (four times o1's samples), on GPUs 1 and 2 (about 13 h). Then mAP for epochs 4-6 on the first 1000 val samples.
    - Before it, o2's first GPU run (`work_dirs/queues/o2_smoke.sh`, `work_dirs/o2-smoke/`): 141 steps and a 5-sample prediction on GPU 2. It checks the losses, the peak memory and the voxel claiming.
      - **Passed.** All losses are finite: at step 100, mask BCE 1.19 and dice 0.96 (both weighted ×2), refiner occupancy 0.39 and class 1.22. The tokens hold o1's level (class 0.10, box 0.51).
      - Speed and memory: 1.48 s per step with one GPU, and 12.8 GB peak, so it fits GPU 2 beside the other user's 5.2 GB.
      - The 5-sample prediction claims objects (object PQ 11.9 at 0 s); the future frames are still untrained.
      - It first failed to load: mmcv's checkpoints save non-persistent buffers too, and `infer_sweep.py` loads strictly. The head's constant buffers (`lo`, `hi`, `code_weights`) are now persistent (7 tests pass). o1's scores are unaffected, since `eval_boxes.py` loads non-strictly.
    - Then o2 starts from o1b (`o2b_object_tokens.py`, `work_dirs/queues/e2e_o2b.sh`), but only if o1b meets the gate and the smoke run passed.
    - **Result: it meets the gate.** mAP 31.7 / 31.7 / 33.0 after epochs 4 / 5 / 6 on the first 1000 val samples (o1 24.4), mATE 0.88 m (1.00), future centre errors 1.14 / 1.54 / 1.99 m at 1 / 2 / 3 s (1.35 / 1.86 / 2.39). It ran at 0.58 s per step from 2 Nov 13:20, about 13.6 h.
    - **o2b started on 3 Nov at 02:35.** On the 300 samples, VPQ 4.9 / 6.1 / 6.5 / 6.2 after epochs 1-4 (step 0: 4.1 / 5.7 / 6.3 / 6.2), trunk mIoU 26.9-27.1. Its training ends about 11:30, then full val, the miss split and the ladder (`e2e_o2b.sh`).
    - Epochs 5 and 6 on the 300 samples: VPQ 5.9 and 6.8.
    - **Full val (3 Nov): VPQ 8.1 and OccSTQ 20.1 (OccAQ 12.7, OccSQ 31.8).** The OccSTQ gate passes (19.9; step 0 also 20.1), but the VPQ gate (9.5) fails.
      - **The tokens detect better than any model so far:** AP 39.4 / 29.7 / 22.3 / 16.9 (step 0 35.8 at 0 s; the design 2 probe 39.5 / 31.6 / 25.7 / 21.5).
      - **They keep IDs over time:** 96 ID switches (0.1%; the probe 4581), and OccAQ 12.7, step 0's.
      - **But their masks are loose:**
        - Object PQ 10.9 / 8.4 / 6.9 / 5.5, against step 0's 12.7 / 9.8 / 8.2 / 6.6.
        - At 0 s, 17.4% of the objects are bloated (the best model 9.6%) and 19.8% found (the best model 22.5%).
        - There are 47.3 false positives off the objects per 100 objects (the probe 26.5).
        - The claim rule lets a token take a refined voxel of any class, so the box-shaped masks take the stuff around an object.
      - Stuff PQ 37.6 and mIoU 36.0 / 32.8 / 30.2 / 27.7 are step 0's level. The trunk is intact (mIoU 27.8 / 25.3 / 23.1 at 1-3 s, E0's).
    - **Its voxels and ceilings (`misses.log`, `ladder.log`; in the ladder table above): the tokens recover objects, but their claims make false segments.**
      - Coverable at 0 / 3 s: 56.3 / 36.3%, the most of any model (step 0 50.5 / 33.0%). Fewer objects are forecast as stuff (15.2% at 0 s against 18.3%) or absent (8.6% against 10.0%). Pedestrians are coverable for 29.6% (the best model 22.1%), cars for 72.8%.
      - So its perfect-head ceiling is the highest too: 37.5 (the best model 32.5), and 59.5 with the true classes.
      - But perfect grouping gives only 14.8 (step 0 15.1), and 30.1 with perfect classes on top (33.0): the stuff voxels its masks claim become false object segments. Its masks reach 55% of the perfect-grouping VPQ (step 0 63%, design 2 65%, design 1 53%).
    - **Its claim thresholds (first 1000 val samples; `work_dirs/queues/o2b_sweep.sh`, `sweep_1000.log`): tighter masks help, but not enough.**
      - As trained: VPQ 5.7 (on the same samples: r1 tuned 6.7, the design 2 probe 6.8, design 2 6.0).
      - A mask threshold of 0.6 / 0.7 gives 6.0 / 6.3. Bloated objects at 0 s fall from 19.2% to 12.7% and off-object false positives from 53.8 to 43.6 per 100 objects, while unclaimed objects rise from 3.2% to 7.2%. AP barely moves (29.0 to 28.7).
      - A score threshold adds little: 0.4 gives 5.7, with mask 0.6 6.0, and 0.5 with mask 0.7 6.2 (off-object false positives 33.8, unclaimed 8.8%).
      - VPQ still rises at 0.7; higher thresholds are untested.
    - **Verdict:** design 3 fails the VPQ gate. Its tokens give the best detection, IDs and coverage of any model, so what loses is the claiming of voxels, not the object branch. On PanoBench's complete objects, its box-shaped masks should fit better (section 0, step 4).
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
