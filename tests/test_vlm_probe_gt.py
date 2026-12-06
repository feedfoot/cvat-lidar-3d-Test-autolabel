"""GĐ1 VLM probe: view labels, sampling, camera box, cache and response parsing (no network, no data)."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.vlm_probe_gt import (
    API_KEY_ENV,
    VARIANTS,
    aligned_ase,
    breakdown,
    api_key,
    box_2d,
    cache_key,
    cheapest_passing,
    cost_usd,
    head_tail_ok,
    head_tail_report,
    camera_center_lidar,
    image_name,
    label_to_yaw,
    load_cache,
    object_group,
    probe,
    ray_azimuth,
    sample_objects,
    stage_probe,
    view_label,
)
from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.virtual_expert import PROMPT_VERSION, crop_window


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


GOOD = '{"view_direction": "rear", "dimensions": {"length": 4.5, "width": 1.9, "height": 1.5}}'


def _interaction(text=GOOD, status="completed"):
    """Shape of google-genai's Interaction: status, output_text, usage.total_*_tokens."""
    return SimpleNamespace(
        status=status, output_text=text, errors=None,
        usage=SimpleNamespace(total_input_tokens=1500, total_output_tokens=40, total_thought_tokens=200),
    )


class _FakeClient:
    """Stands in for genai.Client: client.interactions.create(**params) -> Interaction, or raises."""

    def __init__(self, reply):
        self.calls = []
        self.reply = reply
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls.append(params)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class ProbeTests(unittest.TestCase):
    OBJ = {"sample_token": "s", "camera": "CAM_FRONT", "instance_token": "i", "category": "car"}

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        for v in VARIANTS:
            (self.tmp / image_name(self.OBJ, v)).write_bytes(b"\xff\xd8jpeg")
        self.cache = self.tmp / "cache.jsonl"

    def _probe(self, client, model="gemini-3.8-flash", thinking="low"):
        return probe(client, [self.OBJ], self.tmp, model, thinking, cache_path=self.cache)

    def test_answer_is_parsed_and_cached(self) -> None:
        client = _FakeClient(_interaction())
        first = self._probe(client)
        second = self._probe(client)
        self.assertEqual(len(client.calls), len(VARIANTS))  # second run comes from the cache
        self.assertEqual(first, second)
        self.assertEqual(first[0]["answer"]["view_direction"], "rear")
        self.assertEqual(first[0]["usage"], {"input_tokens": 1500, "output_tokens": 40, "thought_tokens": 200})
        self.assertEqual(first[0]["thinking_level"], "low")
        self.assertIn("at", first[0])
        self.assertIn(cache_key(self.OBJ, "crop", "gemini-3.8-flash", "low"), load_cache(self.cache))

    def test_request_has_image_schema_and_thinking_level(self) -> None:
        client = _FakeClient(_interaction())
        self._probe(client, model="gemini-3.1-flash-lite", thinking="minimal")
        params = client.calls[0]
        self.assertEqual(params["model"], "gemini-3.1-flash-lite")
        self.assertEqual(params["input"][0]["type"], "image")
        self.assertEqual(params["input"][0]["mime_type"], "image/jpeg")
        self.assertEqual(params["response_format"]["mime_type"], "application/json")
        self.assertIn("view_direction", params["response_format"]["schema"]["properties"])
        self.assertEqual(params["generation_config"]["thinking_level"], "minimal")
        self.assertIs(params["store"], False)

    def test_bad_answers_are_recorded_not_guessed(self) -> None:
        cases = {
            "invalid_json": _interaction("not json"),
            "bad_view": _interaction(GOOD.replace("rear", "diagonal")),
            "bad_size": _interaction(GOOD.replace("1.9", "0")),
            "missing_key": _interaction('{"view_direction": "rear"}'),
            "no_text": _interaction(""),
            "bad_size NaN": _interaction(GOOD.replace("1.9", "NaN")),
            "bad_size text": _interaction(GOOD.replace("1.9", '"wide"')),
            "bad_size huge": _interaction(GOOD.replace("1.9", "9" * 400)),
            "missing_key height": _interaction(GOOD.replace(', "height": 1.5', "")),
            "status": _interaction(None, status="incomplete"),  # cut by max tokens / blocked
        }
        for kind, reply in cases.items():
            with self.subTest(kind):
                self.cache.unlink(missing_ok=True)
                rec = self._probe(_FakeClient(reply))[0]
                self.assertEqual(rec["error_type"], kind.split()[0])
                self.assertNotIn("answer", rec)
                self.assertIn(rec["key"], load_cache(self.cache))

    def test_rate_limit_or_network_error_stops_the_run_and_caches_nothing(self) -> None:
        for exc in (RuntimeError("429 RESOURCE_EXHAUSTED"), ConnectionError("down")):
            with self.subTest(type(exc).__name__):
                with self.assertRaises(type(exc)):
                    self._probe(_FakeClient(exc))
                self.assertEqual(load_cache(self.cache), {})
        client = _FakeClient(_interaction())
        self._probe(client)
        self.assertEqual(len(client.calls), len(VARIANTS))  # called again next time

    def test_cache_key_holds_model_and_thinking(self) -> None:
        key = cache_key(self.OBJ, "full", "m", "low")
        self.assertEqual(key.split("|"), ["s", "CAM_FRONT", "i", "full", PROMPT_VERSION, "m", "low"])
        self.assertNotEqual(key, cache_key(self.OBJ, "full", "m", "minimal"))
        self.assertNotEqual(key, cache_key(self.OBJ, "full", "n", "low"))

    def test_cost_bills_thinking_at_the_output_price(self) -> None:
        usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "thought_tokens": 900_000}
        self.assertAlmostEqual(cost_usd("gemini-3.8-flash", usage), 0.75 + 3.75)


class ReportTests(unittest.TestCase):
    def test_aligned_ase(self) -> None:
        self.assertEqual(aligned_ase((4, 2, 1), (4, 2, 1)), 0.0)
        self.assertAlmostEqual(aligned_ase((2, 2, 1), (4, 2, 1)), 0.5)

    def test_head_tail_is_right_within_90_degrees_and_unknown_is_none(self) -> None:
        self.assertTrue(head_tail_ok("rear", 0.0, 0.3))
        self.assertTrue(head_tail_ok("left_side", 0.0, math.pi / 2 + 0.6))
        self.assertFalse(head_tail_ok("front", 0.0, 0.2))  # 180 deg flip
        self.assertIsNone(head_tail_ok("unknown", 0.0, 0.0))

    def test_report_counts_unknown_and_errors_as_wrong_and_picks_cheapest_passing(self) -> None:
        objects = [{"sample_token": f"s{i}", "camera": "C", "instance_token": f"i{i}", "group": "parked_car",
                    "category": "car", "phi": 0.0, "box": [10, 0, 0, 4.6, 2.0, 1.6, 0.0]} for i in range(10)]
        def rec(i, model, view, ok=True):
            r = {"key": f"s{i}|C|i{i}|crop|v2|{model}|low"}
            if ok:
                r["answer"] = {"view_direction": view, "dimensions": {"length": 4.6, "width": 2.0, "height": 1.6}}
            return r
        records = [rec(i, "gemini-3.8-flash", "rear") for i in range(9)] + [rec(9, "gemini-3.8-flash", "unknown")]
        records += [rec(i, "gemini-3.1-flash-lite", "rear") for i in range(8)]
        records += [rec(8, "gemini-3.1-flash-lite", "front"), rec(9, "gemini-3.1-flash-lite", "", ok=False)]
        report = head_tail_report(objects, records)
        flash = report["gemini-3.8-flash|low|crop|car"]
        self.assertEqual((flash["n"], flash["correct"], flash["unknown"], flash["g1_pass"]), (10, 9, 1, True))
        lite = report["gemini-3.1-flash-lite|low|crop|car"]
        self.assertEqual((lite["correct"], lite["errors"], lite["g1_pass"]), (8, 1, False))
        self.assertEqual(flash["size_err_vlm"], 0.0)
        self.assertEqual(cheapest_passing(report)["car"], ("gemini-3.8-flash", "low", "crop"))
        self.assertIsNone(cheapest_passing(report)["pedestrian"])
        self.assertEqual(flash["ase_vlm"], 0.0)
        by_dist = breakdown([dict(o, dist_bin=0, night=False) for o in objects], records, "dist")
        self.assertEqual(by_dist["gemini-3.8-flash|low|crop|all|<20m"], {"n": 10, "correct": 9, "rate": 0.9})
        partial = head_tail_report(objects, records[:5])["gemini-3.8-flash|low|crop|car"]
        self.assertEqual((partial["rate"], partial["complete"], partial["g1_pass"]), (1.0, False, False))


class ApiKeyTests(unittest.TestCase):
    def test_missing_key_stops_before_any_call(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        (tmp / "sample.json").write_text(json.dumps([{"camera": "CAM_FRONT"}]), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != API_KEY_ENV}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("scripts.vlm_probe_gt.api_key", lambda: api_key(tmp / ".env")):
            with self.assertRaises(ConfigurationError) as ctx:
                stage_probe(tmp, 1, ["gemini-3.8-flash"], None)
        self.assertIn(API_KEY_ENV, str(ctx.exception))

    def test_key_from_env_file_is_never_in_the_message(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        (tmp / ".env").write_text(f"{API_KEY_ENV}=secret-value-123\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != API_KEY_ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(api_key(tmp / ".env"), "secret-value-123")
            with self.assertRaises(ConfigurationError) as ctx:
                api_key(tmp / "missing.env")
        self.assertNotIn("secret-value-123", str(ctx.exception))

    def test_thinking_level_not_allowed_for_a_model_stops(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            stage_probe(Path("."), 1, ["gemini-3.1-flash-lite", "gemini-4-hydrogen"], "minimal")
        self.assertIn("gemini-4-hydrogen", str(ctx.exception))

    def test_groups_filter_only_sends_those_groups(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        objs = [{"sample_token": f"s{i}", "camera": "C", "instance_token": f"i{i}", "category": "car",
                 "group": g} for i, g in enumerate(("pedestrian", "parked_car", "two_wheeler"))]
        (tmp / "sample.json").write_text(json.dumps(objs), encoding="utf-8")
        (tmp / "images").mkdir()
        for o in objs:
            for v in VARIANTS:
                (tmp / "images" / image_name(o, v)).write_bytes(b"jpeg")
        client = _FakeClient(_interaction())
        with mock.patch("scripts.vlm_probe_gt.CACHE_PATH", tmp / "c.jsonl"), \
                mock.patch("scripts.vlm_probe_gt.probe.__defaults__", (tmp / "c.jsonl",)):
            stage_probe(tmp, None, ["gemini-3.8-flash"], "high", client=client, groups=["pedestrian", "two_wheeler"])
        self.assertEqual(len(client.calls), 2 * len(VARIANTS))
        self.assertTrue(all(c["generation_config"]["thinking_level"] == "high" for c in client.calls))
        with self.assertRaises(SystemExit):
            stage_probe(tmp, None, ["gemini-3.8-flash"], None, client=client, groups=["cars"])

    def test_unknown_model_stops_with_a_clear_message(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            stage_probe(Path("."), 1, ["gpt-x"], None)
        self.assertIn("gpt-x", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
