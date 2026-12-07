"""Tracker with the virtual expert: VLM picks front/rear of slow tracks, conflicts flag REVIEW, hidden side size."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.core.exceptions import CancelledError, ConfigurationError
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig
from app.modules.lidar_3d.nuscenes_profile import NuScenesFrameCalib, make_T, wrap_angle
from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker, vlm_hidden_size
from app.modules.lidar_3d.tools.limits import class_limits
from app.modules.lidar_3d.virtual_expert import ExpertAnswer

AXIS = 0.85  # world heading of the parked car


class _FakeExpert:
    """Answers every question with one view and one LiDAR-frame yaw (ego frames have no rotation here)."""

    def __init__(self, view: str, yaw_lidar, lwh=(4.6, 1.9, 1.6)) -> None:
        self.answer = ExpertAnswer(view=view, yaw_lidar=yaw_lidar, lwh=lwh)
        self.calls = []

    def ask(self, sample_token, cam, box7, category):
        self.calls.append((sample_token, cam, category))
        return self.answer, "ok"


def _calib(fidx: int, ego_y: float) -> NuScenesFrameCalib:
    return NuScenesFrameCalib(
        lidar_height=1.84, cameras={"CAM_FRONT": "cam"}, sample_token=f"s{fidx}",
        T_lidar_to_global=make_T(np.eye(3), [0.0, ego_y, 0.0]), timestamp=(fidx + 1) * 500_000,
    )


def _cand(box7, num_pts=80) -> FrameCandidate3D:
    return FrameCandidate3D(
        cls_type="car", box7=np.asarray(box7, dtype=np.float64), score2d=0.85, fused_conf=0.80,
        reproj_iou=0.65, num_pts=num_pts, valid_kpts=0, yaw_source="l_shape", flag_color="GREEN",
        branch_attr="A_vehicle_lshape", camera="CAM_FRONT",
    )


def _parked(yaws, length=4.6, ego_step=2.5):
    """Parked car at world (5, 20) seen from an ego driving +Y; one candidate yaw per frame."""
    frames = []
    for fidx, yaw in enumerate(yaws):
        ego_y = ego_step * fidx
        frames.append((fidx, _calib(fidx, ego_y), [_cand([5.0, 20.0 - ego_y, -1.0, length, 1.95, 1.65, wrap_angle(yaw)])]))
    return frames


def _moving(step_m=2.0):
    """Car driving +Y, `step_m` per 0.5 s frame (default 4 m/s)."""
    return [(f, _calib(f, 0.0), [_cand([3.0, 10.0 + step_m * f, -1.0, 4.6, 1.95, 1.65, math.pi / 2])])
            for f in range(4)]


def _run(frames, mode, expert):
    tracker = NuScenesGlobalTracker(NuScenesPipelineConfig(vlm_mode=mode), expert=expert)
    out = tracker.refine_sequence(frames)
    return [out[f][0] for f in sorted(out)]


def _yaw(pred) -> float:
    return pred.cuboid_points[5]


class HeadingTests(unittest.TestCase):
    # LiDAR sign vote is wrong: three of four frames point the other way.
    WRONG_VOTE = [AXIS + math.pi, AXIS + math.pi, AXIS + math.pi, AXIS]

    def test_vlm_picks_the_front_of_a_parked_car_the_lidar_vote_got_wrong(self) -> None:
        old = _run(_parked(self.WRONG_VOTE), "off", None)
        self.assertGreater(abs(wrap_angle(_yaw(old[0]) - AXIS)), math.pi / 2)  # the flip VLM should fix
        expert = _FakeExpert("rear", AXIS + 0.2)
        preds = _run(_parked(self.WRONG_VOTE), "direction", expert)
        self.assertEqual(len(expert.calls), 1)  # one question per track
        for p in preds:
            self.assertLess(abs(wrap_angle(_yaw(p) - AXIS)), 0.05)  # axis stays LiDAR's
            self.assertEqual((p.attributes["yaw_source"], p.attributes["vlm_view"]), ("vlm", "rear"))
            self.assertEqual(p.attributes["lqs_flag"], "OK")

    def test_vlm_across_the_lidar_axis_keeps_the_old_sign_and_flags_review(self) -> None:
        preds = _run(_parked(self.WRONG_VOTE), "direction", _FakeExpert("left_side", AXIS + math.pi / 2))
        self.assertGreater(abs(wrap_angle(_yaw(preds[0]) - AXIS)), math.pi / 2)
        self.assertEqual(preds[0].attributes["lqs_flag"], "REVIEW")
        self.assertEqual(preds[0].attributes["yaw_source"], "l_shape")

    def test_moving_car_keeps_velocity_and_is_only_checked_in_size_mode(self) -> None:
        backwards = _FakeExpert("front", -math.pi / 2)
        preds = _run(_moving(), "direction", backwards)
        self.assertEqual(backwards.calls, [])  # velocity decides, no VLM call
        checked = _run(_moving(), "direction_size", backwards)
        self.assertEqual(len(backwards.calls), 1)
        for p in preds + checked:
            self.assertLess(abs(wrap_angle(_yaw(p) - math.pi / 2)), math.radians(8))
        self.assertEqual(checked[0].attributes["lqs_flag"], "REVIEW")

    def test_slow_mover_takes_its_front_from_the_vlm(self) -> None:
        preds = _run(_moving(step_m=0.1), "direction", _FakeExpert("front", -math.pi / 2))
        for p in preds:
            self.assertLess(abs(wrap_angle(_yaw(p) + math.pi / 2)), math.radians(8))
            self.assertEqual(p.attributes["yaw_source"], "vlm")

    def test_unknown_view_keeps_the_old_heading_without_review(self) -> None:
        preds = _run(_parked([AXIS] * 4), "direction", _FakeExpert("unknown", None))
        self.assertLess(abs(wrap_angle(_yaw(preds[0]) - AXIS)), 0.05)
        self.assertEqual((preds[0].attributes["yaw_source"], preds[0].attributes["vlm_view"]), ("l_shape", "unknown"))
        self.assertEqual(preds[0].attributes["lqs_flag"], "OK")

    def test_conflict_does_not_soften_a_poor_flag(self) -> None:
        frames = _parked([AXIS] * 4)
        frames[1][2][0].flag_color = "RED"
        preds = _run(frames, "direction", _FakeExpert("left_side", AXIS + math.pi / 2))
        self.assertEqual([p.attributes["lqs_flag"] for p in preds], ["REVIEW", "POOR", "REVIEW", "REVIEW"])

    def test_missing_pose_names_the_frame_before_any_question(self) -> None:
        frames = _parked([AXIS] * 4)
        frames[2][1].T_lidar_to_global = None
        expert = _FakeExpert("rear", AXIS)
        with self.assertRaisesRegex(ConfigurationError, "Frame 2 .*no LiDAR pose"):
            _run(frames, "direction", expert)
        self.assertEqual(expert.calls, [])

    def test_dropped_tracks_are_not_asked(self) -> None:
        frames = _parked([AXIS] * 4)
        flicker = _cand([-15.0, 20.0, -1.0, 4.6, 1.95, 1.65, 0.0])  # seen in one middle frame, weak
        flicker.fused_conf = 0.05
        frames[1][2].append(flicker)
        for f, _cal, cands in frames:  # a second track on top of the parked car
            cands.append(_cand([5.6, 20.0 - 2.5 * f, -1.0, 4.6, 1.95, 1.65, AXIS], num_pts=20))
        expert = _FakeExpert("rear", AXIS)
        tracker = NuScenesGlobalTracker(NuScenesPipelineConfig(vlm_mode="direction"), expert=expert)
        self.assertEqual(len(tracker._associate_sequence(frames)), 3)
        out = tracker.refine_sequence(frames)
        self.assertEqual([len(out[f]) for f in sorted(out)], [1] * 4)
        self.assertEqual(len(expert.calls), 1)

    def test_cancel_stops_before_the_next_question(self) -> None:
        frames = [(f, c, cands + [_cand([-15.0, 20.0 - 2.5 * f, -1.0, 4.6, 1.95, 1.65, 0.0])])
                  for f, c, cands in _parked([AXIS] * 4)]
        expert = _FakeExpert("rear", AXIS)
        tracker = NuScenesGlobalTracker(NuScenesPipelineConfig(vlm_mode="direction"), expert=expert)
        tracker.refine_sequence(frames)
        self.assertEqual(len(expert.calls), 2)  # two cars, two questions
        expert.calls.clear()
        with self.assertRaises(CancelledError):
            tracker.refine_sequence(frames, should_cancel=lambda: len(expert.calls) >= 1)
        self.assertEqual(len(expert.calls), 1)

    def test_off_mode_never_asks_and_enabled_mode_needs_an_expert(self) -> None:
        self.assertNotIn("vlm_view", _run(_parked([AXIS] * 4), "off", None)[0].attributes)
        with self.assertRaises(ConfigurationError):
            NuScenesGlobalTracker(NuScenesPipelineConfig(vlm_mode="direction"))
        with self.assertRaises(ConfigurationError):
            NuScenesGlobalTracker(NuScenesPipelineConfig(vlm_mode="on"), expert=_FakeExpert("rear", 0.0))
        with self.assertRaises(ConfigurationError):
            NuScenesPipelineConfig.from_dict({"vlm_mode": "on"})


class SizeTests(unittest.TestCase):
    def test_car_seen_only_from_the_rear_takes_its_length_from_the_vlm(self) -> None:
        frames = _parked([AXIS] * 4, length=2.5)
        expert = _FakeExpert("rear", AXIS, lwh=(4.6, 3.0, 1.6))
        sized = _run(frames, "direction_size", expert)
        heading_only = _run(frames, "direction", expert)
        self.assertAlmostEqual(sized[0].cuboid_points[6], 4.6, places=3)
        self.assertAlmostEqual(sized[0].cuboid_points[7], heading_only[0].cuboid_points[7], places=3)  # width seen
        self.assertAlmostEqual(heading_only[0].cuboid_points[6], 2.5, places=3)
        # Grown away from the sensor: the near (rear) face stays put, so the centre moves 1.05 m along the axis.
        shift = np.subtract(sized[0].cuboid_points[:2], heading_only[0].cuboid_points[:2])
        np.testing.assert_allclose(shift, 1.05 * np.array([math.cos(AXIS), math.sin(AXIS)]), atol=1e-3)

    def test_view_only_answer_turns_the_heading_but_not_the_size(self) -> None:
        frames = _parked([AXIS] * 4, length=2.5)
        sized = _run(frames, "direction_size", _FakeExpert("rear", AXIS, lwh=None))
        heading_only = _run(frames, "direction", _FakeExpert("rear", AXIS))
        np.testing.assert_allclose(sized[0].cuboid_points[:9], heading_only[0].cuboid_points[:9])

    def test_parked_box_stays_put_when_the_ego_drives_past(self) -> None:
        # Ego goes from y=0 to y=36 past the car at y=20: the grown side must not flip mid-track.
        preds = _run(_parked([AXIS] * 4, length=2.5, ego_step=12.0), "direction_size", _FakeExpert("rear", AXIS))
        centres = np.array([[p.cuboid_points[0], p.cuboid_points[1] + 12.0 * f] for f, p in enumerate(preds)])  # world
        np.testing.assert_allclose(centres, np.repeat(centres[:1], len(preds), axis=0), atol=1e-6)
        self.assertAlmostEqual(preds[0].cuboid_points[6], 4.6, places=3)

    def test_conflicting_vlm_does_not_resize(self) -> None:
        preds = _run(_parked([AXIS] * 4, length=2.5), "direction_size", _FakeExpert("left_side", AXIS + math.pi / 2))
        self.assertAlmostEqual(preds[0].cuboid_points[6], 2.5, places=3)
        self.assertEqual(preds[0].attributes["lqs_flag"], "REVIEW")

    def test_vlm_size_is_clamped_and_never_shrinks_the_lidar_box(self) -> None:
        l_max = class_limits("car")[0][1]
        self.assertEqual(vlm_hidden_size("car", "front", (2.5, 1.9), (9.0, 1.9, 1.6)), (l_max, 1.9))
        self.assertEqual(vlm_hidden_size("car", "rear", (4.8, 1.9), (4.2, 1.9, 1.6)), (4.8, 1.9))
        self.assertEqual(vlm_hidden_size("car", "unknown", (2.5, 1.9), (4.6, 1.9, 1.6)), (2.5, 1.9))


if __name__ == "__main__":
    unittest.main()
