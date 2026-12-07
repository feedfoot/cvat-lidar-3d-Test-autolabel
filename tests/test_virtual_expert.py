"""Virtual expert: heading from the VLM's view label, cache, retries and modes (fake client, no network)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, NuScenesPipelineConfig

from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib
from app.modules.lidar_3d.virtual_expert import (
    VirtualExpert,
    append_cache,
    load_cache,
    make_expert,
    request_key,
    yaw_from_view,
)

# Camera at the LiDAR origin looking along lidar +x (lidar x -> camera z, y -> -x, z -> -y).
T_FRONT = np.eye(4)
T_FRONT[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
CAM = NuScenesCameraCalib(name="CAM_FRONT", K=np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]]),
                          T_lidar_to_cam=T_FRONT, width=1600, height=900)
CAR_AHEAD = [10.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0]
GOOD = '{"view_direction": "rear", "dimensions": {"length": 4.6, "width": 1.9, "height": 1.5}}'


def _interaction(text=GOOD, status="completed"):
    return SimpleNamespace(status=status, output_text=text, errors=None,
                           usage=SimpleNamespace(total_input_tokens=1500, total_output_tokens=40,
                                                 total_thought_tokens=160))


class _FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls.append(params)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _image(_sample, _camera):
    return np.zeros((900, 1600, 3), dtype=np.uint8)


class YawFromViewTests(unittest.TestCase):
    def test_labels_give_the_lidar_heading(self) -> None:
        self.assertAlmostEqual(yaw_from_view("rear", T_FRONT, [10.0, 0.0]), 0.0)
        self.assertAlmostEqual(abs(yaw_from_view("front", T_FRONT, [10.0, 0.0])), math.pi)
        self.assertAlmostEqual(yaw_from_view("left_side", T_FRONT, [10.0, 0.0]), math.pi / 2)
        self.assertAlmostEqual(yaw_from_view("right_side", T_FRONT, [10.0, 0.0]), -math.pi / 2)
        self.assertIsNone(yaw_from_view("unknown", T_FRONT, [10.0, 0.0]))

    def test_ray_follows_the_object_position(self) -> None:
        # Object ahead-left at 45 deg, seen from the rear: it heads along the ray.
        self.assertAlmostEqual(yaw_from_view("rear", T_FRONT, [10.0, 10.0]), math.pi / 4)


class VirtualExpertTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = Path(tempfile.mkdtemp()) / "pipeline.jsonl"

    def _expert(self, client, mode="live"):
        return VirtualExpert(client, _image, mode=mode, cache_path=self.cache)

    def test_answer_is_cached_and_reused_across_runs(self) -> None:
        client = _FakeClient(_interaction())
        ans, why = self._expert(client).ask("s0", CAM, CAR_AHEAD, "car")
        self.assertEqual(why, "ok")
        self.assertEqual((ans.view, ans.lwh), ("rear", (4.6, 1.9, 1.5)))
        self.assertAlmostEqual(ans.yaw_lidar, 0.0)
        params = client.calls[0]
        self.assertEqual((params["model"], params["generation_config"]["thinking_level"]), ("gemini-3.8-flash", "low"))
        self.assertEqual(params["input"][0]["mime_type"], "image/jpeg")
        self.assertIs(params["store"], False)
        again = self._expert(client)  # new run, same cache file
        ans2, _ = again.ask("s0", CAM, CAR_AHEAD, "car")
        self.assertEqual(ans2, ans)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(again.stats, {"cache_hit": 1, "answered": 1})

    def test_view_only_answer_is_queued_again_only_when_the_size_is_needed(self) -> None:
        self._expert(_FakeClient(_interaction())).ask("s0", CAM, CAR_AHEAD, "car")
        rec = next(iter(load_cache(self.cache).values()))
        append_cache(self.cache, {**rec, "answer": {"view_direction": "rear", "dimensions": None}})
        for vlm_mode, expert_mode, queued in (("direction_size", "collect", 1), ("direction", "collect", 0),
                                              ("direction_size", "cache_only", 0)):
            expert = make_expert(vlm_mode, expert_mode, _image, cache_path=self.cache)
            ans, _ = expert.ask("s0", CAM, CAR_AHEAD, "car")
            self.assertEqual(len(expert.pending), queued, (vlm_mode, expert_mode))
            self.assertEqual(ans is None, bool(queued))

    def test_classes_that_failed_g1_and_boxes_out_of_view_are_not_asked(self) -> None:
        client = _FakeClient(_interaction())
        expert = self._expert(client)
        self.assertEqual(expert.ask("s0", CAM, CAR_AHEAD, "pedestrian"), (None, "class not asked"))
        self.assertEqual(expert.ask("s0", CAM, [-10.0, 0, 0, 4.5, 1.9, 1.6, 0.0], "car"), (None, "not in camera"))
        self.assertEqual(client.calls, [])

    def test_api_error_is_retried_once_then_gives_no_answer_and_no_cache(self) -> None:
        down = _FakeClient(ConnectionError("down"))
        self.assertEqual(self._expert(down).ask("s0", CAM, CAR_AHEAD, "car"), (None, "API error"))
        self.assertEqual(len(down.calls), 2)
        self.assertFalse(self.cache.exists())
        flaky = _FakeClient(ConnectionError("blip"), _interaction())
        ans, why = self._expert(flaky).ask("s0", CAM, CAR_AHEAD, "car")
        self.assertEqual((why, ans.view), ("ok", "rear"))

    def test_api_errors_in_a_row_stop_the_run(self) -> None:
        expert = self._expert(_FakeClient(ConnectionError("down")))
        boxes = [[10.0 + i, 0, 0, 4.5, 1.9, 1.6, 0.0] for i in range(3)]
        for box in boxes[:2]:
            self.assertEqual(expert.ask("s0", CAM, box, "car"), (None, "API error"))
        with self.assertRaisesRegex(ConfigurationError, "3 questions in a row .ConnectionError"):
            expert.ask("s0", CAM, boxes[2], "car")

    def test_transient_error_in_the_cache_is_asked_again(self) -> None:
        self._expert(_FakeClient(_interaction())).ask("s0", CAM, CAR_AHEAD, "car")
        key = next(iter(load_cache(self.cache)))
        for error_type in ("batch_error", "status"):
            self.cache.unlink()
            append_cache(self.cache, {"key": key, "error_type": error_type, "error": "503 unavailable"})
            self.assertIsNone(self._expert(None, mode="cache_only").ask("s0", CAM, CAR_AHEAD, "car")[0])
            collect = self._expert(None, mode="collect")
            collect.ask("s0", CAM, CAR_AHEAD, "car")
            self.assertEqual(list(collect.pending), [key])
            self.assertEqual(self._expert(_FakeClient(_interaction())).ask("s0", CAM, CAR_AHEAD, "car")[1], "ok")

    def test_damaged_last_line_is_skipped_and_does_not_swallow_the_next_record(self) -> None:
        good = {"key": "a", "answer": {"view_direction": "rear", "dimensions": None}}
        append_cache(self.cache, good)
        with self.cache.open("a", encoding="utf-8") as f:
            f.write('{"key": "b", "ans')
        append_cache(self.cache, {**good, "key": "c"})
        with self.assertLogs("app.modules.lidar_3d.virtual_expert", "WARNING") as logs:
            self.assertEqual(sorted(load_cache(self.cache)), ["a", "c"])
        self.assertIn("line 2", logs.output[0])

    def test_bad_answer_is_retried_once_then_cached_as_an_error(self) -> None:
        client = _FakeClient(_interaction('{"view_direction": "diagonal"}'))
        ans, why = self._expert(client).ask("s0", CAM, CAR_AHEAD, "car")
        self.assertIsNone(ans)
        self.assertIn("expected view_direction", why)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(self._expert(client).ask("s0", CAM, CAR_AHEAD, "car")[0], None)
        self.assertEqual(len(client.calls), 2)  # the error came from the cache

    def test_collect_queues_requests_and_cache_only_never_calls(self) -> None:
        collect = self._expert(None, mode="collect")
        self.assertEqual(collect.ask("s0", CAM, CAR_AHEAD, "truck"), (None, "pending batch"))
        self.assertEqual(len(collect.pending), 1)
        self.assertEqual(self._expert(None, mode="cache_only").ask("s0", CAM, CAR_AHEAD, "car"), (None, "not cached"))

    def test_live_mode_needs_a_client_and_modes_are_checked(self) -> None:
        with self.assertRaises(ValueError):
            self._expert(None)
        with self.assertRaises(ValueError):
            self._expert(None, mode="dry")

    def test_request_key_rounds_the_box_to_the_pixel(self) -> None:
        a = request_key("s", "CAM_FRONT", [10.2, 20.4, 30.0, 40.0], "car", "m", "low")
        self.assertEqual(a, request_key("s", "CAM_FRONT", [9.9, 19.6, 30.3, 39.8], "car", "m", "low"))
        self.assertNotEqual(a, request_key("s", "CAM_FRONT", [10.2, 20.4, 30.0, 40.0], "truck", "m", "low"))


class _DeniedModels:
    def get(self, model):
        raise PermissionError("403 for key=secret-value-123")


class PreflightTests(unittest.TestCase):
    def test_off_needs_nothing_and_bad_modes_fail(self) -> None:
        self.assertIsNone(make_expert("off", "live", _image))
        with self.assertRaises(ConfigurationError):
            make_expert("on", "live", _image)
        with self.assertRaises(ConfigurationError):
            make_expert("direction", "dry", _image)

    def test_live_without_key_or_access_fails_before_any_frame(self) -> None:
        with mock.patch("app.modules.lidar_3d.virtual_expert.api_key", side_effect=ConfigurationError("no key")):
            with self.assertRaisesRegex(ConfigurationError, "no key"):
                make_expert("direction", "live", _image)
        denied = SimpleNamespace(models=_DeniedModels())
        with mock.patch("app.modules.lidar_3d.virtual_expert.api_key", return_value="k"),                 mock.patch("google.genai.Client", return_value=denied):
            with self.assertRaises(ConfigurationError) as ctx:
                make_expert("direction", "live", _image)
        self.assertNotIn("secret-value-123", str(ctx.exception))

    def test_cache_only_needs_no_client_and_pipeline_needs_an_expert(self) -> None:
        cache = Path(tempfile.mkdtemp()) / "c.jsonl"
        self.assertEqual(make_expert("direction", "cache_only", _image, cache_path=cache).mode, "cache_only")
        with self.assertRaises(ConfigurationError):
            NuScenesFrustumPipeline(".", config=NuScenesPipelineConfig(vlm_mode="direction"))


if __name__ == "__main__":
    unittest.main()
