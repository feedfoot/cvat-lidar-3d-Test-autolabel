"""Filtering the AutoExpert authors' 3D results to an evaluation split."""

from __future__ import annotations

import unittest

from scripts.autoexpert_filter_results import filter_results


def _box(token: str) -> dict:
    return {"sample_token": token, "detection_name": "car", "detection_score": 0.5}


class FilterResultsTests(unittest.TestCase):
    def test_keeps_covered_scenes_and_lists_scenes_without_results(self) -> None:
        results = {"a1": [_box("a1")], "a2": [], "x9": [_box("x9")]}
        kept, without = filter_results(results, {"A": ["a1", "a2"], "B": ["b1", "b2"]})
        self.assertEqual(sorted(kept), ["a1", "a2"])  # empty sample kept, other split dropped
        self.assertEqual(without, ["B"])

    def test_partly_covered_scene_fails_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "A: results for 1/2"):
            filter_results({"a1": []}, {"A": ["a1", "a2"]})


if __name__ == "__main__":
    unittest.main()
