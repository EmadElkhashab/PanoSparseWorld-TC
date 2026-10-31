"""CPU tests for the voxel refiner (models/panoptic/voxel_refiner.py, idea 2 step 1). Run from the repo root:
pytest -q tests/test_voxel_refiner.py
"""
import numpy as np
import torch

from models.panoptic.voxel_refiner import FREE, VoxelRefiner, lovasz_softmax, refine_frame

CAR, ROAD, VEG = 4, 11, 16
GRID = (8, 8, 2)


def small_refiner():
    return VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID)


def toy_outs(points_vox, probs, N=1):
    """Trunk outputs with one anchor per point (P = 1) at the centres of the given voxels."""
    pts = (torch.tensor(points_vox, dtype=torch.float) + 0.5) / torch.tensor(GRID, dtype=torch.float)
    A = len(points_vox)
    logits = torch.logit(torch.tensor(probs, dtype=torch.float).clamp(1e-4, 1 - 1e-4))
    return dict(all_refine_pts=[pts.view(1, A, 1, 3).repeat(N, 1, 1, 1)],
                all_cls_scores=[logits.view(1, A, 1, -1).repeat(N, 1, 1, 1)],
                query_feat=torch.zeros(N, A, 16))


def test_volume_puts_each_point_in_its_voxel_and_height_channel():
    r = small_refiner()
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    vol = r._volume(toy_outs([[2, 3, 1], [2, 3, 1]], [p, p]))       # two points in voxel (2, 3, z = 1)
    S, Z = 17, GRID[2]
    assert vol.shape == (1, (S + 1 + 4) * Z, 8, 8)
    assert torch.isclose(vol[0, CAR * Z + 1, 2, 3], torch.tensor(0.9), atol=1e-4)          # mean class probability
    assert torch.isclose(vol[0, S * Z + 1, 2, 3], torch.log1p(torch.tensor(2.0)))          # log point count
    assert float(vol[0, CAR * Z + 0, 2, 3]) == 0 and float(vol[0, CAR * Z + 1, 3, 3]) == 0  # nothing elsewhere


def test_losses_are_finite_and_training_lowers_them():
    torch.manual_seed(0)
    r = small_refiner()
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    outs = toy_outs([[2, 3, 0], [5, 5, 1]], [p, p])
    sem = torch.full((1, *GRID), FREE, dtype=torch.long)
    sem[0, 2, 3, 0], sem[0, 2, 4, 0], sem[0, 5, 5, 1] = CAR, CAR, ROAD
    opt = torch.optim.Adam(r.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        losses = r.loss(outs, sem)
        total = sum(losses.values())
        first = float(total) if first is None else first
        opt.zero_grad()
        total.backward()
        opt.step()
    assert torch.isfinite(total) and float(total) < 0.5 * first


def test_refine_drops_adds_and_gives_added_object_voxels_a_neighbouring_id():
    loc = np.array([[1, 1, 0], [1, 2, 0], [5, 5, 0]])
    result = dict(occ_loc=loc, sem_pred=np.array([CAR, CAR, ROAD]), inst_pred=np.array([3, 3, 0], dtype=np.uint16),
                  sem_pred_trunk=np.array([CAR, CAR, ROAD]))
    occupied = torch.zeros(GRID, dtype=torch.bool)
    classes = torch.full(GRID, ROAD, dtype=torch.long)
    occupied[1, 1, 0] = True                       # kept (with the head's ID and class)
    occupied[2, 1, 0], classes[2, 1, 0] = True, CAR  # added next to ID 3
    occupied[5, 5, 0], classes[5, 5, 0] = True, VEG  # kept without an ID: the refined class
    occupied[6, 6, 1] = True                       # added stuff (road), no ID
    out = refine_frame(result, occupied, classes)  # (1, 2, 0) is dropped: refined free
    at = {tuple(l): (int(s), int(i), int(t)) for l, s, i, t in
          zip(out['occ_loc'].tolist(), out['sem_pred'], out['inst_pred'], out['sem_pred_trunk'])}
    assert at[(1, 1, 0)] == (CAR, 3, CAR)
    assert at[(1, 2, 0)] == (FREE, 0, CAR)         # dropped, but the trunk's forecast keeps it
    assert at[(2, 1, 0)] == (CAR, 3, FREE)         # added: the neighbour's ID, free in the trunk's forecast
    assert at[(5, 5, 0)] == (VEG, 0, ROAD)
    assert at[(6, 6, 1)] == (ROAD, 0, FREE)
    assert len(at) == 5


def test_ids_grow_through_added_object_voxels_with_more_fill_iterations():
    result = dict(occ_loc=np.array([[1, 1, 0]]), sem_pred=np.array([CAR]), inst_pred=np.array([5], dtype=np.uint16),
                  sem_pred_trunk=np.array([CAR]))
    occupied = torch.zeros(GRID, dtype=torch.bool)
    classes = torch.full(GRID, CAR, dtype=torch.long)
    occupied[1, 1, 0] = occupied[2, 1, 0] = occupied[3, 1, 0] = True     # a chain of two added car voxels
    ids = []
    for iters in (1, 2):
        out = refine_frame(result, occupied, classes, fill_iters=iters)
        at = dict(zip(map(tuple, out['occ_loc'].tolist()), out['inst_pred'].tolist()))
        ids.append((at[(2, 1, 0)], at[(3, 1, 0)]))
    assert ids == [(5, 0), (5, 5)]                                          # one voxel per iteration


def test_trim_stuff_drops_ids_where_the_refined_class_is_not_an_object():
    loc = np.array([[1, 1, 0], [1, 2, 0]])
    result = dict(occ_loc=loc, sem_pred=np.array([CAR, CAR]), inst_pred=np.array([3, 3], dtype=np.uint16),
                  sem_pred_trunk=np.array([CAR, CAR]))
    occupied = torch.zeros(GRID, dtype=torch.bool)
    occupied[1, 1, 0] = occupied[1, 2, 0] = True
    classes = torch.full(GRID, CAR, dtype=torch.long)
    classes[1, 2, 0] = ROAD                                   # the refiner sees road under the car's ID
    for trim, expected in ((False, (CAR, 3)), (True, (ROAD, 0))):
        out = refine_frame(result, occupied, classes, trim_stuff=trim)
        at = {tuple(l): (int(s), int(i)) for l, s, i in zip(out['occ_loc'].tolist(), out['sem_pred'], out['inst_pred'])}
        assert at[(1, 1, 0)] == (CAR, 3) and at[(1, 2, 0)] == expected


def test_fill_same_class_grows_an_id_only_into_voxels_of_its_class():
    PED = 7
    result = dict(occ_loc=np.array([[1, 1, 0], [4, 1, 0]]), sem_pred=np.array([CAR, PED]),
                  inst_pred=np.array([9, 2], dtype=np.uint16), sem_pred_trunk=np.array([CAR, PED]))
    occupied = torch.zeros(GRID, dtype=torch.bool)
    classes = torch.full(GRID, ROAD, dtype=torch.long)
    occupied[1, 1, 0] = occupied[4, 1, 0] = True
    occupied[2, 1, 0], classes[2, 1, 0] = True, PED  # added between the car (ID 9) and the pedestrian (ID 2)
    occupied[3, 1, 0], classes[3, 1, 0] = True, PED
    got = []
    for same in (False, True):
        out = refine_frame(result, occupied, classes, fill_iters=2, fill_same_class=same)
        at = {tuple(l): (int(s), int(i)) for l, s, i in zip(out['occ_loc'].tolist(), out['sem_pred'], out['inst_pred'])}
        got.append((at[(2, 1, 0)], at[(3, 1, 0)]))
    assert got[0] == ((CAR, 9), (PED, 2))   # any neighbouring ID: the car takes the pedestrian voxel beside it
    assert got[1] == ((PED, 2), (PED, 2))   # only the pedestrian's ID grows into pedestrian voxels


def test_lovasz_softmax_is_one_minus_iou_per_class_on_hard_predictions():
    labels = torch.tensor([0, 0, 1, 1])
    probs = torch.eye(2)[torch.tensor([0, 1, 1, 1])]           # one voxel of class 0 predicted as 1
    expected = ((1 - 1 / 2) + (1 - 2 / 3)) / 2                 # IoU 1/2 for class 0, 2/3 for class 1
    assert abs(float(lovasz_softmax(probs, labels)) - expected) < 1e-6
    assert float(lovasz_softmax(torch.eye(2)[labels], labels)) == 0


def test_lovasz_term_only_with_its_weight_and_it_trains():
    torch.manual_seed(0)
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    outs = toy_outs([[2, 3, 0], [5, 5, 1]], [p, p])
    sem = torch.full((1, *GRID), FREE, dtype=torch.long)
    sem[0, 2, 3, 0], sem[0, 2, 4, 0], sem[0, 5, 5, 1] = CAR, CAR, ROAD
    assert 'loss_refine_lovasz' not in small_refiner().loss(outs, sem)
    r = VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID, lovasz_weight=1.0)
    opt = torch.optim.Adam(r.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        lov = r.loss(outs, sem)['loss_refine_lovasz']
        first = float(lov) if first is None else first
        opt.zero_grad()
        sum(r.loss(outs, sem).values()).backward()
        opt.step()
    assert torch.isfinite(lov) and float(lov) < 0.5 * first


def test_no_id_drops_ids_but_keeps_the_voxels_and_classes():
    result = dict(occ_loc=np.array([[1, 1, 0], [1, 2, 0]]), sem_pred=np.array([CAR, CAR]),
                  inst_pred=np.array([3, 3], dtype=np.uint16), sem_pred_trunk=np.array([CAR, CAR]))
    occupied = torch.zeros(GRID, dtype=torch.bool)
    occupied[1, 1, 0] = occupied[1, 2, 0] = True
    classes = torch.full(GRID, CAR, dtype=torch.long)
    no_id = torch.zeros(GRID, dtype=torch.bool)
    no_id[1, 2, 0] = True                                  # an uncertain shell voxel
    out = refine_frame(result, occupied, classes, no_id=no_id)
    at = {tuple(l): (int(s), int(i)) for l, s, i in zip(out['occ_loc'].tolist(), out['sem_pred'], out['inst_pred'])}
    assert at == {(1, 1, 0): (CAR, 3), (1, 2, 0): (CAR, 0)}


def image_outs(T=2):
    """One camera at the origin looking along +x (focal 4 px, 8 x 8 image, the features at full resolution): channel 0
    is 1 on the image's left half (+y) and 2 on its right half, channel 1 is 5 everywhere. Frame 1 lies 3 m to the
    right of the current frame (fut2cur moves its points by -3 m in y)."""
    ego2cam = torch.tensor([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.float)
    K = torch.tensor([[4, 0, 4, 0], [0, 4, 4, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float)
    feat = torch.zeros(1, 1, 2, 8, 8)
    feat[0, 0, 0, :, :4], feat[0, 0, 0, :, 4:], feat[0, 0, 1] = 1, 2, 5
    shift = torch.eye(4)
    shift[1, 3] = -3
    fut2cur = [torch.eye(4)[None], shift[None]][:T]
    return dict(neck_feats=[feat], fut2cur=fut2cur,
                img_metas=[dict(lidar2img=(K @ ego2cam)[None].numpy(), ego2lidar=np.eye(4), img_shape=[(8, 8, 3)])])


def image_refiner():
    r = VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID, image_dims=2, image_in_dims=2, num_views=1,
                     pc_range=(-4, -4, -1, 4, 4, 1))                 # 1 m voxels
    with torch.no_grad():
        r.image_proj.weight.copy_(torch.eye(2)[:, :, None, None])
        r.image_proj.bias.zero_()
    return r


def test_image_volume_samples_the_cameras_that_see_each_voxel_in_the_current_frame():
    vol = image_refiner()._image_volume(image_outs())
    Z = GRID[2]
    assert vol.shape == (2, 2 * Z + 1, 8, 8)
    assert torch.isclose(vol[0, 0 * Z + 1, 6, 5], torch.tensor(1.0))   # x 2.5, y 1.5: the image's left half
    assert torch.isclose(vol[0, 0 * Z + 1, 6, 2], torch.tensor(2.0))   # y -1.5: its right half
    assert torch.isclose(vol[0, 1 * Z + 0, 6, 5], torch.tensor(5.0))   # channel 1, the lower height
    assert float(vol[0, :2 * Z, 1, 4].abs().sum()) == 0                # x -2.5: behind the camera, unseen
    assert torch.isclose(vol[1, 0 * Z + 1, 6, 5], torch.tensor(2.0))   # frame 1: 3 m to the right in the current frame
    assert float(vol[0, -1].abs().max()) == 0 and float(vol[1, -1].min()) == 1   # the frame's time


def test_image_features_train_with_the_refiner():
    torch.manual_seed(0)
    r = image_refiner()
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    outs = {**toy_outs([[6, 5, 1], [6, 2, 1]], [p, p], N=2), **image_outs()}
    sem = torch.full((2, *GRID), FREE, dtype=torch.long)
    sem[:, 6, 5, 1], sem[:, 6, 2, 1] = CAR, ROAD
    losses = r.loss(outs, sem)
    sum(losses.values()).backward()
    assert all(torch.isfinite(v) for v in losses.values())
    assert r.image_proj.weight.grad.abs().sum() > 0
    assert r.stem[0].in_channels == (17 + 1 + 4 + 2) * GRID[2] + 1


def test_image_frames_add_the_spread_over_earlier_views_and_their_share():
    """A second view: the same camera 1 m further back (an earlier frame, projected from the current ego frame as
    compose_lidar2img does), seeing 3 in channel 0 and 5 in channel 1 everywhere."""
    outs = image_outs()
    ego2past = torch.tensor([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=torch.float)
    K = torch.tensor([[4, 0, 4, 0], [0, 4, 4, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float)
    past = torch.zeros(1, 1, 2, 8, 8)
    past[0, 0, 0], past[0, 0, 1] = 3, 5
    outs['neck_feats'] = [torch.cat([outs['neck_feats'][0], past], 1)]
    outs['img_metas'][0]['lidar2img'] = np.concatenate([outs['img_metas'][0]['lidar2img'], (K @ ego2past)[None].numpy()])
    r = VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID, image_dims=2, image_in_dims=2, num_views=1,
                     image_frames=2, pc_range=(-4, -4, -1, 4, 4, 1))
    with torch.no_grad():
        r.image_proj.weight.copy_(torch.eye(2)[:, :, None, None])
        r.image_proj.bias.zero_()
    vol = r._image_volume(outs)
    Z, D = GRID[2], 2
    assert vol.shape == (2, (2 * D + 1) * Z + 1, 8, 8)
    assert torch.isclose(vol[0, 0 * Z + 1, 6, 5], torch.tensor(1.0))              # the current frame's mean as before
    assert torch.isclose(vol[0, (D + 0) * Z + 1, 6, 5], torch.tensor(1.0))        # channel 0: 1 now, 3 before
    assert torch.isclose(vol[0, (D + 1) * Z + 1, 6, 5], torch.tensor(0.0), atol=1e-3)  # channel 1: 5 in both views
    assert torch.isclose(vol[0, 2 * D * Z + 1, 6, 5], torch.tensor(1.0))          # both views see it
    assert float(vol[0, D * Z:, 1, 4][:-1].abs().sum()) == 0                       # x -2.5: neither view sees it
    assert r.stem[0].in_channels == (17 + 1 + 4) * Z + (2 * D + 1) * Z + 1


def test_thing_bias_turns_near_ties_into_objects_only():
    r = small_refiner()
    logits = torch.zeros(1, 17, *GRID)
    logits[0, 15, 0, 0, 0], logits[0, CAR, 0, 0, 0] = 1.0, 0.6      # manmade, a car close behind
    logits[0, 15, 1, 0, 0], logits[0, CAR, 1, 0, 0] = 3.0, 0.6      # manmade, far ahead
    assert int(r._classes(logits)[0, 0, 0, 0]) == 15
    r.test_cfg['thing_bias'] = 0.5
    classes = r._classes(logits)
    assert int(classes[0, 0, 0, 0]) == CAR and int(classes[0, 1, 0, 0]) == 15


def test_image_head_learns_the_rendered_labels_and_its_class_probabilities_are_sampled():
    torch.manual_seed(0)
    r = VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID, image_dims=2, image_in_dims=2, num_views=1,
                     pc_range=(-4, -4, -1, 4, 4, 1), image_head=8, image_seg_weight=1.0)
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    outs = {**toy_outs([[6, 5, 1], [6, 2, 1]], [p, p], N=2), **image_outs()}
    sem = torch.full((2, *GRID), FREE, dtype=torch.long)
    sem[:, 6, 5, 1], sem[:, 6, 2, 1] = CAR, ROAD
    seg = torch.full((1, 1, 8, 8), 255, dtype=torch.uint8)
    seg[0, 0, 2:, :4], seg[0, 0, 2:, 4:] = CAR, ROAD               # the image's left half shows a car; rows 0-1 unseen
    Z, D = GRID[2], 17 + 2
    assert r.stem[0].in_channels == (17 + 1 + 4) * Z + D * Z + 1
    assert r._image_volume(outs).shape == (2, D * Z + 1, 8, 8)
    assert 'loss_refine_seg' not in r.loss(outs, sem)               # no targets, no 2D loss
    opt = torch.optim.Adam(r.parameters(), lr=1e-2)
    first = None
    for _ in range(40):
        losses = r.loss(outs, sem, gt_seg_2d=seg)
        first = float(losses['loss_refine_seg']) if first is None else first
        opt.zero_grad()
        sum(losses.values()).backward()
        opt.step()
    assert all(torch.isfinite(v) for v in losses.values()) and float(losses['loss_refine_seg']) < 0.2 * first
    logits = r._image_maps(outs['neck_feats'][0][0, :1])[1]
    assert int(logits[0, :, 4, 1].argmax()) == CAR and int(logits[0, :, 4, 6].argmax()) == ROAD


def depth_refiner(fixed=True):
    """image_refiner with a 2D head and a depth head over 0-4 m in 1 m bins, with fixed its logits on the bin 2-3 m."""
    torch.manual_seed(0)
    r = VoxelRefiner(embed_dims=16, feat_dims=4, hidden=16, grid=GRID, image_dims=2, image_in_dims=2, num_views=1,
                     pc_range=(-4, -4, -1, 4, 4, 1), image_head=8, image_seg_weight=1.0, depth_bins=4,
                     depth_range=(0.0, 4.0), image_depth_weight=1.0)
    if not fixed:
        return r
    with torch.no_grad():
        r.image_depth.weight.zero_()
        r.image_depth.bias.copy_(torch.tensor([0.0, 0.0, 20.0, 0.0, 0.0]))
    return r


def test_depth_targets_are_bins_with_one_for_no_surface_and_none_outside_the_range():
    r = depth_refiner()
    t = r._depth_target(torch.tensor([0.0, 0.5, 2.5, 3.99, 4.0, 9.0]))
    assert t.tolist() == [4, 0, 2, 3, -100, -100]


def test_depth_evidence_marks_the_surface_the_free_space_before_it_and_the_hidden_voxels_behind():
    r = depth_refiner()
    vol = r._image_volume(image_outs(T=1))
    Z, D, S = GRID[2], 17 + 2, 17
    assert vol.shape == (1, (D + 3 + S) * Z + 1, 8, 8)
    assert r.stem[0].in_channels == (17 + 1 + 4) * Z + (D + 3 + S) * Z + 1
    at = lambda c, x: float(vol[0, c * Z + 1, x, 4])          # noqa: E731  (y 0.5 m, z 0.5 m)
    assert at(D, 6) > 0.99 and at(D + 1, 5) > 0.99 and at(D + 2, 7) > 0.99   # surface at 2.5 m, free 1.5, hidden 3.5
    assert at(D, 5) < 0.01 and at(D + 1, 6) < 0.01 and at(D + 2, 6) < 0.01
    classes = vol[0, (D + 3) * Z + 1:(D + 3 + S) * Z + 1:Z, 6, 4]
    assert abs(float(classes.sum()) - 1) < 0.02 and float(vol[0, (D + 3) * Z + 1:(D + 3 + S) * Z + 1:Z, 5, 4].sum()) < 0.02
    assert float(vol[0, D * Z:(D + 3 + S) * Z, 1, 4].abs().sum()) == 0              # behind the camera: no evidence


def test_depth_head_learns_the_rendered_depths():
    r = depth_refiner(fixed=False)
    p = np.full(17, 0.01)
    p[CAR] = 0.9
    outs = {**toy_outs([[6, 5, 1], [6, 2, 1]], [p, p], N=2), **image_outs()}
    sem = torch.full((2, *GRID), FREE, dtype=torch.long)
    sem[:, 6, 5, 1], sem[:, 6, 2, 1] = CAR, ROAD
    seg = torch.full((1, 1, 8, 8), 255, dtype=torch.uint8)
    dep = torch.zeros(1, 1, 8, 8)
    seg[0, 0, 2:, :4], dep[0, 0, 2:, :4] = CAR, 1.5                # the left half sees a car 1.5 m away
    seg[0, 0, 2:, 4:], dep[0, 0, 2:, 4:] = ROAD, 3.5
    assert 'loss_refine_depth' not in r.loss(outs, sem, gt_seg_2d=seg)   # no depth targets, no depth loss
    opt = torch.optim.Adam(r.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        losses = r.loss(outs, sem, gt_seg_2d=seg, gt_depth_2d=dep)
        first = float(losses['loss_refine_depth']) if first is None else first
        opt.zero_grad()
        sum(losses.values()).backward()
        opt.step()
    assert all(torch.isfinite(v) for v in losses.values()) and float(losses['loss_refine_depth']) < 0.2 * first
    depth = r._image_maps(outs['neck_feats'][0][0, :1], with_depth=True)[2].argmax(1)
    assert int(depth[0, 4, 1]) == 1 and int(depth[0, 4, 6]) == 3 and int(depth[0, 0, 1]) == 4   # rows 0-1: no surface
