"""Baseline helpers of scripts/nuscenes_tune_eval.py: parked flips, scene grouping, author file checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.nuscenes_tune_eval import _evaluate_author, _parked_flips, _scene_frames


def _ds():
    return SimpleNamespace(
        samples_by_tok={"a": {"scene_token": "S1"}, "b": {"scene_token": "S2"}, "c": {"scene_token": "S1"}},
        scenes_by_tok={"S1": {"name": "scene-1"}, "S2": {"name": "scene-2"}},
    )


class BaselineHelperTests(unittest.TestCase):
    def test_parked_flips_sum_over_vehicle_classes_only(self) -> None:
        metrics = {"per_class": {
            "car": {"flip": {"static_flips": 2, "static_tp": 10}},
            "bus": {"flip": {"static_flips": 1, "static_tp": 5}},
            "pedestrian": {"flip": {"static_flips": 9, "static_tp": 9}},
            "truck": None,
        }}
        self.assertEqual(_parked_flips(metrics), {"flips": 3, "tp": 15, "flip_rate": 0.2})
        self.assertIsNone(_parked_flips({"per_class": {}})["flip_rate"])

    def test_scene_frames_group_tokens_by_scene_in_order(self) -> None:
        self.assertEqual(_scene_frames(_ds(), ["a", "b", "c"]), {"scene-1": ["a", "c"], "scene-2": ["b"]})

    def test_author_file_with_other_samples_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(json.dumps({"results": {"a": [], "x": []}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "2 samples, expected the 3"):
                _evaluate_author(_ds(), ["a", "b", "c"], path)


if __name__ == "__main__":
    unittest.main()
