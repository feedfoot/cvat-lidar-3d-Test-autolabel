"""Auto Label adapter with the VLM vehicle heading: on by default, checked before a run, frames named by token."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import BackendType, DataType
from app.core.exceptions import ConfigurationError
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.lidar_3d import adapter as adapter_mod
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig
from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib, NuScenesFrameCalib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
META = TaskMetadata(
    task_id=1, task_name="t", data_type=DataType.POINTCLOUD_3D, total_frames=2, active_frames=[0, 1],
    frame_names={0: "a.pcd", 1: "b.pcd"}, labels=[CVATLabelInfo(id=1, name="car", type="cuboid")],
)


def _calib(token: str) -> NuScenesFrameCalib:
    cam = NuScenesCameraCalib(name="CAM_FRONT", K=np.eye(3), T_lidar_to_cam=np.eye(4), width=16, height=9)
    return NuScenesFrameCalib(lidar_height=1.84, cameras={"CAM_FRONT": cam}, sample_token=token)


class AdapterVlmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = adapter_mod.Lidar3DDetectionAdapter()
        self.mgr = LocalModelManager(load_settings(root_dir=PROJECT_ROOT))

    def _run(self, tokens, tracker, stats=None):
        """predict_sequence on two frames; returns the arguments make_expert got."""
        expert = SimpleNamespace(stats=stats or {})
        pipe = MagicMock(config=NuScenesPipelineConfig(), expert=expert)
        pipe.extract_frame_candidates.return_value = []

        def build(_root, *, config, expert):
            pipe.config, pipe.expert = config, expert
            return pipe

        with patch.object(adapter_mod, "make_expert", return_value=expert) as make, \
                patch.object(adapter_mod, "NuScenesFrustumPipeline", side_effect=build), \
                patch.object(adapter_mod, "NuScenesDetector2D"), \
                patch.object(adapter_mod, "NuScenesGlobalTracker", tracker), \
                patch.object(self.adapter, "_load_nuscenes_frame_calib", side_effect=[_calib(t) for t in tokens]), \
                patch.object(adapter_mod, "load_pointcloud_and_calib",
                             return_value=(np.zeros((20, 4), dtype=np.float32), None)):
            self.adapter.predict_sequence([(0, self.dir / "a.pcd"), (1, self.dir / "b.pcd")], META, {},
                                          BackendType.LOCAL, self.mgr)
        return expert, make.call_args.args

    def _write_images(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for stem, grey in (("a", 0), ("b", 200)):
            cv2.imwrite(str(self.dir / f"{stem}_context_CAM_FRONT.jpg"), np.full((9, 16, 3), grey, np.uint8))

    def test_default_run_gives_the_tracker_a_live_expert_that_finds_images_by_token(self) -> None:
        self._write_images()
        tracker = MagicMock()
        tracker.return_value.refine_sequence.return_value = {}
        expert, (mode, expert_mode, load) = self._run(["tok-a", "tok-b"], tracker)
        self.assertEqual((mode, expert_mode), ("direction", "live"))
        self.assertIs(tracker.call_args.kwargs["expert"], expert)
        self.assertEqual(tracker.call_args.args[0].vlm_mode, "direction")
        self.assertGreater(load("tok-b", "CAM_FRONT").mean(), 150)
        with self.assertRaisesRegex(ConfigurationError, "a.pcd has no readable CAM_BACK"):
            load("tok-a", "CAM_BACK")

    def test_unanswered_questions_fail_the_run(self) -> None:
        self._write_images()
        tracker = MagicMock()
        tracker.return_value.refine_sequence.return_value = {}
        with self.assertRaisesRegex(ConfigurationError, "2 question.s. got no answer"):
            self._run(["tok-a", "tok-b"], tracker, stats={"answered": 5, "api_error": 2})

    def test_missing_or_repeated_sample_token_fails_naming_the_frame(self) -> None:
        self._write_images()
        for tokens, frame in ((["", "x"], "Frame 0"), (["unknown", "x"], "Frame 0"), (["x", "x"], "Frame 1")):
            with self.subTest(tokens), self.assertRaisesRegex(ConfigurationError, frame):
                self._run(tokens, MagicMock())

    def test_preflight_reports_a_missing_key_and_off_needs_none(self) -> None:
        no_key = patch("app.modules.lidar_3d.virtual_expert.api_key", side_effect=ConfigurationError("no key"))
        with no_key, patch.object(self.adapter, "_is_builtin_available", return_value=(True, "")):
            rep = self.adapter.preflight_check(META, {}, BackendType.LOCAL, self.mgr)
            self.assertFalse(rep.compatible)
            self.assertIn("no key", rep.summary)
            off = self.adapter.preflight_check(META, {"vlm_mode": "off"}, BackendType.LOCAL, self.mgr)
            self.assertTrue(off.compatible)


if __name__ == "__main__":
    unittest.main()
