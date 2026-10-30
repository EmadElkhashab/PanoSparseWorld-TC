"""Tests for dynamic_iou.py on tiny synthetic scenes. Run: pytest -q test_dynamic_iou.py"""
import numpy as np

from dynamic_iou import count_recall, dynamic_class_iou, recall_table
from panoptic_metrics import FREE_CLASS
from test_eval_panoptic import CAR, SHAPE, STEPS, infos_for, write_scene


def write_preds(root, gt_root, infos, car_from_k):
    """Predictions equal to the labels, except that the car is missing in frames k >= car_from_k."""
    for i, info in enumerate(infos):
        arrays = {}
        for k, step in enumerate(STEPS):
            j = min(i + step, len(infos) - 1)
            sem = np.load(gt_root / infos[j]["scene_name"] / infos[j]["token"] / "labels.npz")["semantics"].copy()
            if k >= car_from_k:
                sem[sem == CAR] = FREE_CLASS
            occ = np.argwhere(sem != FREE_CLASS)
            arrays.update({f"occ_loc_{k}": occ, f"sem_pred_{k}": sem[tuple(occ.T)]})
        np.savez_compressed(root / (info["token"] + ".npz"), **arrays)


def test_dynamic_class_iou_reads_only_the_semantic_blocks(tmp_path):
    names = ["car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle", "bicycle"]
    log = ""
    for h in range(2):
        log += "===> per class IoU of 10 samples:\n" + "".join(f"===> {c} - IoU = {10 * h + n}\n" for n, c in enumerate(names))
        log += "===> driveable_surface - IoU = 70\n===> mIoU of 10 samples: 30\n"
        log += "===> per class IoU of 10 samples:\n===> occupied - IoU = 50\n===> mIoU of 10 samples: 50\n"
    (tmp_path / "val.log").write_text(log)
    rows = dynamic_class_iou(str(tmp_path / "val.log"))
    assert len(rows) == 2 and rows[1]["car"] == 10 and rows[0]["mean"] == 3.5 and rows[1]["mean"] == 13.5


def test_moving_and_static_voxels_are_counted_apart(tmp_path):
    infos = infos_for(8)
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    pred.mkdir()
    write_scene(gt, infos)
    write_preds(pred, gt, infos, car_from_k=1)
    id_to_token = {"scene-0": {1: "car"}}
    for speed, moving in ((1.0, 1), (0.2, 0)):
        speeds = {info["token"]: {"car": speed} for info in infos}
        c = count_recall(infos, str(gt), str(pred), STEPS, speeds, id_to_token, 0.5, range(len(infos)), SHAPE)
        assert c[0, moving].tolist() == [32, 32, 32]       # 8 samples x 4 car voxels, all found at 0 s
        assert c[1, moving].tolist() == [24, 0, 0]         # 6 samples reach 1 s, the car is missing there
        assert c[:, 1 - moving].sum() == 0
        table = recall_table(c)
        name = "moving" if moving else "static"
        assert table[0][f"{name}_class"] == 100.0 and table[1][f"{name}_occupied"] == 0.0
