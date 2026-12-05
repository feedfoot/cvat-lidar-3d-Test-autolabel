"""AutoExpert authors' boxes -> LIDAR_TOP predictions."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.autoexpert_results import author_preds
from app.modules.lidar_3d.nuscenes_dataset import global_box_to_lidar
from app.modules.lidar_3d.nuscenes_profile import LT3D_TO_DET, make_T, quat_to_rot


def _yaw_quat(yaw: float) -> list:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]  # wxyz


class _FakeDataset:
    """LIDAR_TOP sits at global (100, 50, 2), rotated +90 deg about z."""

    def __init__(self) -> None:
        self.T_lidar_to_global = make_T(quat_to_rot(_yaw_quat(math.pi / 2)), [100.0, 50.0, 2.0])

    def global_to_lidar(self, sample_token: str) -> np.ndarray:
        return np.linalg.inv(self.T_lidar_to_global)


def _box(name: str, score: float, translation=(100.0, 60.0, 2.5), yaw=math.pi / 2) -> dict:
    return {
        "sample_token": "s0", "translation": list(translation), "size": [2.0, 4.5, 1.6],
        "rotation": _yaw_quat(yaw), "velocity": [0.0, 0.0], "detection_name": name,
        "detection_score": score, "attribute_name": "",
    }


class GlobalBoxToLidarTests(unittest.TestCase):
    def test_moves_into_lidar_frame_and_swaps_size_to_lwh(self) -> None:
        T = _FakeDataset().global_to_lidar("s0")
        b = _box("car", 0.5)
        box = global_box_to_lidar(T, b["translation"], b["rotation"], b["size"])
        # 10 m north of the sensor, which faces north -> 10 m straight ahead; heading along the sensor x axis.
        np.testing.assert_allclose(box, [10.0, 0.0, 0.5, 4.5, 2.0, 1.6, 0.0], atol=1e-4)


class AuthorPredsTests(unittest.TestCase):
    def test_threshold_and_fold_to_10_classes(self) -> None:
        results = {"s0": [_box("car", 0.5), _box("car", 0.1), _box("stroller", 0.9)]}
        preds = author_preds(_FakeDataset(), results, score_threshold=0.2)
        self.assertEqual([p["category"] for p in preds["s0"]], ["car", "stroller"])
        folded = author_preds(_FakeDataset(), results, score_threshold=0.0, category_map=LT3D_TO_DET)
        self.assertEqual([p["category"] for p in folded["s0"]], ["car", "car"])
        self.assertEqual(folded["s0"][0]["confidence"], 0.5)

    def test_sample_with_no_box_left_is_kept_empty(self) -> None:
        preds = author_preds(_FakeDataset(), {"s0": [_box("car", 0.1)]}, score_threshold=0.2)
        self.assertEqual(preds, {"s0": []})

    def test_unknown_class_fails_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "s0.*'wheelchair'"):
            author_preds(_FakeDataset(), {"s0": [_box("wheelchair", 0.5)]}, score_threshold=0.0)
        with self.assertRaisesRegex(ValueError, "s0"):
            author_preds(_FakeDataset(), {"s0": [_box("car", float("nan"))]}, score_threshold=0.0)
        with self.assertRaisesRegex(ValueError, "s0"):
            author_preds(_FakeDataset(), {"s0": [dict(_box("car", 0.5), rotation=[0.0] * 4)]}, score_threshold=0.0)
        with self.assertRaisesRegex(ValueError, "s0"):
            author_preds(_FakeDataset(), {"s0": [_box("car", 0.5, translation=(float("nan"), 0, 0))]}, 0.0)
        with self.assertRaisesRegex(ValueError, "s0"):
            author_preds(_FakeDataset(), {"s0": [dict(_box("car", 0.5), size=[1.9, 0.0, 1.5])]}, 0.0)
        with self.assertRaises(ValueError):
            author_preds(_FakeDataset(), {}, score_threshold=1.5)


if __name__ == "__main__":
    unittest.main()
