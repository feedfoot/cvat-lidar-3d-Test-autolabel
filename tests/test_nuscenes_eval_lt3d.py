"""18-class (LT3D) evaluation and the "ready box" metric."""

from __future__ import annotations

import math
import unittest
from typing import Any, Dict, List

import numpy as np

from app.modules.lidar_3d.nuscenes_eval import (
    LT3D_CLASS_RANGE_M,
    LT3D_MIN_PRECISION,
    LT3D_MIN_RECALL,
    _compute_101pt_ap,
    _is_valid_gt,
    evaluate_nuscenes,
    evaluate_ready_boxes,
)
from app.modules.lidar_3d.nuscenes_profile import (
    LT3D_CLASSES,
    LT3D_TO_DET,
    NUSC_CATEGORY_TO_DET,
    NUSC_CATEGORY_TO_LT3D,
    NUSC_DET_CLASSES,
)


def _gt(cls: str, x: float, y: float, inst: str, pts: int = 10, yaw: float = 0.3) -> Dict[str, Any]:
    return {
        "category": cls,
        "box": [x, y, 0.0, 4.0, 2.0, 1.6, yaw],
        "num_lidar_pts": pts,
        "num_radar_pts": 0,
        "instance_token": inst,
    }


def _pred(gt: Dict[str, Any], **changes: Any) -> Dict[str, Any]:
    box = list(gt["box"])
    for key, value in changes.items():
        box[{"x": 0, "y": 1, "l": 3, "w": 4, "h": 5, "yaw": 6}[key]] = value
    return {"category": gt["category"], "box": box, "confidence": 1.0}


def _synthetic_scene(classes: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Two frames, three valid GT per class, plus GT that the range / point filters must drop."""
    frames: Dict[str, List[Dict[str, Any]]] = {}
    for f in range(2):
        gts = []
        for ci, cls in enumerate(classes):
            for k in range(3):
                angle = 2 * math.pi * (ci * 3 + k) / (len(classes) * 3)
                r = 8.0 + 2.0 * k
                gts.append(_gt(cls, r * math.cos(angle), r * math.sin(angle), f"{cls}-{k}"))
            gts.append(_gt(cls, 80.0, 0.0, f"{cls}-far"))  # beyond every class range
            gts.append(_gt(cls, 5.0, 5.0 + ci, f"{cls}-empty", pts=0))  # no lidar/radar points
        frames[f"f{f}"] = gts
    return frames


class CategoryMapTests(unittest.TestCase):
    def test_lt3d_map_covers_the_18_classes(self) -> None:
        self.assertEqual(len(LT3D_CLASSES), 18)
        self.assertEqual(set(NUSC_CATEGORY_TO_LT3D.values()), set(LT3D_CLASSES))
        self.assertEqual(NUSC_CATEGORY_TO_LT3D["vehicle.emergency.police"], "emergency_vehicle")
        self.assertEqual(NUSC_CATEGORY_TO_LT3D["human.pedestrian.stroller"], "stroller")
        self.assertEqual(NUSC_CATEGORY_TO_LT3D["movable_object.trafficcone"], "traffic_cone")
        for dropped in ("human.pedestrian.wheelchair", "static_object.bicycle_rack", "animal"):
            self.assertNotIn(dropped, NUSC_CATEGORY_TO_LT3D)

    def test_lt3d_to_det_agrees_with_the_10_class_map(self) -> None:
        for category, lt3d in NUSC_CATEGORY_TO_LT3D.items():
            self.assertEqual(LT3D_TO_DET.get(lt3d), NUSC_CATEGORY_TO_DET.get(category), category)
        self.assertEqual(set(LT3D_TO_DET.values()), set(NUSC_DET_CLASSES))
        for dropped in ("stroller", "personal_mobility", "pushable_pullable", "debris", "emergency_vehicle"):
            self.assertNotIn(dropped, LT3D_TO_DET)

    def test_every_lt3d_class_has_a_range(self) -> None:
        self.assertEqual(set(LT3D_CLASS_RANGE_M), set(LT3D_CLASSES))


class GtAsPredictionTests(unittest.TestCase):
    def test_18_classes_ap_is_one(self) -> None:
        gts = _synthetic_scene(LT3D_CLASSES)
        preds = {
            fid: [_pred(g) for g in frame if _is_valid_gt(g, g["category"], LT3D_CLASS_RANGE_M)]
            for fid, frame in gts.items()
        }
        res = evaluate_nuscenes(
            preds, gts, LT3D_CLASSES, LT3D_CLASS_RANGE_M, LT3D_MIN_PRECISION, LT3D_MIN_RECALL,
            devkit_interp=True,
        )
        for cls in LT3D_CLASSES:
            self.assertEqual(res["per_class"][cls]["gt_count"], 6, cls)
            self.assertAlmostEqual(res["per_class"][cls]["ap"], 1.0, places=6, msg=cls)
        self.assertAlmostEqual(res["mAP_all_classes"], 1.0, places=6)
        self.assertEqual(res["classes_without_gt"], [])

    def test_18_classes_folded_to_10_ap_is_one(self) -> None:
        gts18 = _synthetic_scene(LT3D_CLASSES)
        gts10 = {
            fid: [dict(g, category=LT3D_TO_DET[g["category"]]) for g in frame if g["category"] in LT3D_TO_DET]
            for fid, frame in gts18.items()
        }
        preds = {fid: [_pred(g) for g in frame if _is_valid_gt(g, g["category"])] for fid, frame in gts10.items()}
        res = evaluate_nuscenes(preds, gts10)
        for cls in NUSC_DET_CLASSES:
            self.assertGreater(res["per_class"][cls]["gt_count"], 0, cls)
            self.assertAlmostEqual(res["per_class"][cls]["ap"], 1.0, places=6, msg=cls)
        self.assertEqual(res["per_class"]["pedestrian"]["gt_count"], 4 * 6)

    def test_class_without_gt_counts_zero_in_all_class_map(self) -> None:
        gts = _synthetic_scene(["car"])
        preds = {fid: [_pred(g) for g in frame if _is_valid_gt(g, "car")] for fid, frame in gts.items()}
        res = evaluate_nuscenes(preds, gts, ["car", "debris"])
        self.assertAlmostEqual(res["mAP"], 1.0, places=6)
        self.assertAlmostEqual(res["mAP_all_classes"], 0.5, places=6)
        self.assertEqual(res["classes_without_gt"], ["debris"])


class DevkitInterpolationTests(unittest.TestCase):
    def test_devkit_interpolation_is_not_above_the_envelope(self) -> None:
        # Scores: hit, miss, hit, hit over 4 GT -> precision dips, so the two curves differ.
        tp = np.array([1.0, 0.0, 1.0, 1.0])
        fp = 1.0 - tp
        envelope = _compute_101pt_ap(tp, fp, 4, 0.0, 0.0)
        devkit = _compute_101pt_ap(tp, fp, 4, 0.0, 0.0, devkit_interp=True)
        self.assertLess(devkit, envelope)
        self.assertGreater(devkit, 0.5)


class ReadyBoxTests(unittest.TestCase):
    def _run(self, preds, gts, frames=("f0",), check_ids=False):
        return evaluate_ready_boxes(preds, gts, {"scene": list(frames)}, check_ids=check_ids)

    @staticmethod
    def _track(ids):
        """Predictions for one car moving along x, with the given track id per frame."""
        gts = {f"f{i}": [_gt("car", 10.0 + 0.5 * i, 0.0, "a")] for i in range(len(ids))}
        preds = {
            fid: ([] if tid is None else [dict(_pred(g[0]), track_id=tid)])
            for (fid, g), tid in zip(gts.items(), ids)
        }
        return preds, gts

    def test_exact_box_is_ready(self) -> None:
        g = _gt("car", 10.0, 0.0, "a")
        res = self._run({"f0": [_pred(g)]}, {"f0": [g]})
        self.assertEqual((res["ready"], res["fix"], res["missing"], res["extra"]), (1, 0, 0, 0))
        self.assertEqual(res["ready_rate"], 1.0)
        self.assertFalse(res["id_checked"])

    def test_each_deviation_needs_a_fix(self) -> None:
        g = _gt("car", 10.0, 0.0, "a")
        cases = {
            "center": _pred(g, x=10.6),
            "yaw": _pred(g, yaw=0.3 + math.radians(20.0)),
            "size": _pred(g, l=4.0 * 0.7, w=2.0 * 0.7, h=1.6 * 0.7),
        }
        for reason, pred in cases.items():
            res = self._run({"f0": [pred]}, {"f0": [g]})
            self.assertEqual((res["ready"], res["fix"]), (0, 1), reason)
            self.assertEqual(res["fail_reasons"][reason], 1, reason)

    def test_traffic_cone_ignores_yaw(self) -> None:
        g = _gt("traffic_cone", 10.0, 0.0, "c")
        res = self._run({"f0": [_pred(g, yaw=2.0)]}, {"f0": [g]})
        self.assertEqual(res["ready"], 1)

    def test_id_switch_needs_a_fix(self) -> None:
        preds, gts = self._track([7, 8])
        res = self._run(preds, gts, frames=("f0", "f1"), check_ids=True)
        self.assertTrue(res["id_checked"])
        self.assertEqual((res["ready"], res["fix"]), (1, 1))
        self.assertEqual(res["fail_reasons"]["id"], 1)

    def test_same_id_across_frames_is_ready(self) -> None:
        preds, gts = self._track([7, 7])
        res = self._run(preds, gts, frames=("f0", "f1"), check_ids=True)
        self.assertEqual(res["ready"], 2)

    def test_untracked_boxes_on_consecutive_frames_need_a_fix(self) -> None:
        preds, gts = self._track([-1, -1, 5])
        res = self._run(preds, gts, frames=("f0", "f1", "f2"), check_ids=True)
        self.assertEqual(res["fail_reasons"]["id"], 2)
        self.assertEqual(res["ready"], 1)

    def test_no_id_check_after_a_missed_frame(self) -> None:
        preds, gts = self._track([7, None, 9])
        res = self._run(preds, gts, frames=("f0", "f1", "f2"), check_ids=True)
        self.assertEqual((res["ready"], res["missing"], res["fail_reasons"]["id"]), (2, 1, 0))

    def test_first_frame_of_next_scene_is_not_compared_with_previous_scene(self) -> None:
        preds, gts = self._track([7, 8])
        res = evaluate_ready_boxes(preds, gts, {"A": ["f0"], "B": ["f1"]}, check_ids=True)
        self.assertEqual(res["ready"], 2)

    def test_check_ids_fails_loudly_on_bad_input(self) -> None:
        g = _gt("car", 10.0, 0.0, "a")
        with self.assertRaises(ValueError):  # no prediction has a track id
            self._run({"f0": [_pred(g)]}, {"f0": [g]}, check_ids=True)
        no_token = dict(g, instance_token="")
        with self.assertRaisesRegex(ValueError, "f0"):
            self._run({"f0": [dict(_pred(g), track_id=1)]}, {"f0": [no_token]}, check_ids=True)
        with self.assertRaises(ValueError):  # frame listed in two scenes
            evaluate_ready_boxes({}, {"f0": [g]}, {"A": ["f0"], "B": ["f0"]}, check_ids=False)

    def test_far_box_is_extra_and_unmatched_gt_is_missing(self) -> None:
        g = _gt("car", 10.0, 0.0, "a")
        stray = _pred(_gt("car", 30.0, 0.0, "x"))
        res = self._run({"f0": [stray]}, {"f0": [g]})
        self.assertEqual((res["ready"], res["fix"], res["missing"], res["extra"]), (0, 0, 1, 1))
        self.assertEqual(res["missing_rate"], 1.0)
        self.assertEqual(res["extra_per_frame"], 1.0)

    def test_frames_outside_scene_order_fail_loudly(self) -> None:
        g = _gt("car", 10.0, 0.0, "a")
        with self.assertRaises(ValueError):
            evaluate_ready_boxes({"f9": [_pred(g)]}, {"f9": [g]}, {"scene": ["f0"]}, check_ids=False)


if __name__ == "__main__":
    unittest.main()
