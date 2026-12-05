"""GĐ1 VLM probe: view labels, sampling, camera box, cache and response parsing (no network, no data)."""

from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.vlm_probe_gt import (
    VARIANTS,
    box_2d,
    cache_key,
    camera_center_lidar,
    crop_window,
    image_name,
    label_to_yaw,
    load_cache,
    object_group,
    probe,
    ray_azimuth,
    sample_objects,
    view_label,
)
from scripts.vlm_probe_prompt import PROMPT_VERSION


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


class ViewLabelTests(unittest.TestCase):
    def test_object_ahead_of_camera(self) -> None:
        phi = ray_azimuth([0.0, 0.0], [10.0, 0.0])
        self.assertEqual(phi, 0.0)
        self.assertEqual(view_label(0.0, phi), "rear")
        self.assertEqual(view_label(math.pi, phi), "front")
        self.assertEqual(view_label(math.pi / 2, phi), "left_side")
        self.assertEqual(view_label(-math.pi / 2, phi), "right_side")

    def test_yaw_label_yaw_round_trip_is_within_45_degrees(self) -> None:
        rng = random.Random(0)
        for _ in range(1000):
            yaw, phi = rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)
            back = label_to_yaw(view_label(yaw, phi), phi)
            self.assertLessEqual(_angle_diff(back, yaw), math.pi / 4 + 1e-9)

    def test_unknown_label_has_no_yaw(self) -> None:
        self.assertIsNone(label_to_yaw("unknown", 0.0))

    def test_camera_centre_is_minus_rt(self) -> None:
        T = np.eye(4)
        T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # camera looking along lidar +x
        T[:3, 3] = -np.array(T[:3, :3]) @ np.array([1.5, 0.2, 1.8])
        np.testing.assert_allclose(camera_center_lidar(T), [1.5, 0.2, 1.8], atol=1e-9)


class SamplingTests(unittest.TestCase):
    def test_groups(self) -> None:
        self.assertEqual(object_group({"category": "car", "velocity": [0.05, 0.0]}), "parked_car")
        self.assertEqual(object_group({"category": "car", "velocity": [3.0, 0.0]}), "moving_car")
        self.assertIsNone(object_group({"category": "car", "velocity": None}))
        self.assertEqual(object_group({"category": "motorcycle"}), "two_wheeler")
        self.assertEqual(object_group({"category": "bus"}), "truck_bus")
        self.assertIsNone(object_group({"category": "barrier"}))

    def test_one_box_per_instance_cap_per_cell_and_seeded(self) -> None:
        cands = [
            {"instance_token": f"i{i}", "group": "pedestrian", "dist_bin": i % 2, "frame": f}
            for i in range(30) for f in range(3)
        ]
        a = sample_objects(cands, per_cell=10, seed=0)
        self.assertEqual(a, sample_objects(cands, per_cell=10, seed=0))
        self.assertEqual(len({o["instance_token"] for o in a}), len(a))
        self.assertEqual(sum(o["dist_bin"] == 0 for o in a), 10)
        self.assertEqual(len(sample_objects(cands, per_cell=100, seed=0)), 30)  # short cell: take all


class CameraBoxTests(unittest.TestCase):
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # lidar x -> camera z

    def test_box_ahead_projects_around_the_image_centre(self) -> None:
        b = box_2d([10.0, 0.0, 0.0, 4.0, 2.0, 1.6, 0.0], self.K, self.T, 1600, 900)
        self.assertIsNotNone(b)
        self.assertAlmostEqual((b[0] + b[2]) / 2, 800.0, delta=1.0)
        self.assertAlmostEqual((b[1] + b[3]) / 2, 450.0, delta=1.0)

    def test_box_behind_the_camera_is_not_visible(self) -> None:
        self.assertIsNone(box_2d([-10.0, 0.0, 0.0, 4.0, 2.0, 1.6, 0.0], self.K, self.T, 1600, 900))

    def test_crop_is_at_least_512_and_inside_the_image(self) -> None:
        x1, y1, x2, y2 = crop_window([10, 10, 30, 30], 1600, 900)
        self.assertEqual((x1, y1), (0, 0))
        self.assertGreaterEqual(x2 - x1, 512)
        self.assertGreaterEqual(y2 - y1, 512)


def _fake_message(stop_reason: str = "end_turn", text: str = '{"view_direction": "rear", '
                  '"dimensions": {"length": 4.5, "width": 1.9, "height": 1.5}}'):
    return SimpleNamespace(
        stop_reason=stop_reason, stop_details=None,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=1500, output_tokens=300),
    )


class _FakeClient:
    def __init__(self, message):
        self.calls = 0
        self.message = message
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls += 1
        assert params["output_config"]["format"]["type"] == "json_schema"
        assert params["messages"][0]["content"][0]["type"] == "image"
        return self.message


class ProbeTests(unittest.TestCase):
    OBJ = {"sample_token": "s", "camera": "CAM_FRONT", "instance_token": "i", "category": "car"}

    def _run(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for v in VARIANTS:
                (tmp / image_name(self.OBJ, v)).write_bytes(b"\xff\xd8jpeg")
            cache = tmp / "cache.jsonl"
            first = probe(client, [self.OBJ], tmp, "high", cache_path=cache)
            second = probe(client, [self.OBJ], tmp, "high", cache_path=cache)
            return first, second, load_cache(cache)

    def test_answer_is_parsed_and_cached(self) -> None:
        client = _FakeClient(_fake_message())
        first, second, cache = self._run(client)
        self.assertEqual(client.calls, len(VARIANTS))  # second run comes from the cache
        self.assertEqual(first, second)
        self.assertEqual(first[0]["answer"]["view_direction"], "rear")
        self.assertEqual(first[0]["usage"], {"input_tokens": 1500, "output_tokens": 300})
        self.assertIn(cache_key(self.OBJ, "crop", "claude-opus-5-5", "high"), cache)

    def test_refusal_and_bad_json_are_recorded_not_guessed(self) -> None:
        refused, _, _ = self._run(_FakeClient(_fake_message(stop_reason="refusal")))
        self.assertEqual(refused[0]["error"], "stop_reason=refusal")
        self.assertNotIn("answer", refused[0])
        broken, _, _ = self._run(_FakeClient(_fake_message(text="not json")))
        self.assertTrue(broken[0]["error"].startswith("invalid JSON"))

    def test_cache_key_holds_every_part(self) -> None:
        key = cache_key(self.OBJ, "full", "m", "low")
        self.assertEqual(key.split("|"), ["s", "CAM_FRONT", "i", "full", PROMPT_VERSION, "m", "low"])


if __name__ == "__main__":
    unittest.main()
