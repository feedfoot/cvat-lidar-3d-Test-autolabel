"""Offline unit and E2E tests for the nuScenes 3D sensor profile."""

from __future__ import annotations

import io
import json
import math
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import BackendType, DataType, ShapeType
from app.core.exceptions import ConfigurationError
from app.core.ir import CanonicalTrack
from app.cvat.client import CVATClient
from app.cvat.media_downloader import MediaDownloader
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_DET_CLASSES,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    build_nuscenes_pcd_bytes,
    camera_heading,
    make_T,
    parse_nuscenes_pcd_header,
    rot_z,
    wrap_angle,
)
from app.modules.lidar_3d.tools.pcd_io import parse_pcd_bytes
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState, make_synthetic_jpeg

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_job(tc: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = tc.get(f"/api/jobs/{job_id}").json()
        if st["state"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.2)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s.")


class TestNuScenesProfile(unittest.TestCase):
    def test_virtual_camera_frame_rotation_roundtrip(self) -> None:
        # Camera facing nuScenes +Y: camera Z_cam points along LiDAR +Y, X_cam along +X, Y_cam along -Z.
        # In row-vector/column-vector p_cam = R_l2c @ p_lidar:
        #   [1, 0, 0] -> [1, 0, 0] (right)
        #   [0, 1, 0] -> [0, 0, 1] (forward depth)
        #   [0, 0, 1] -> [0,-1, 0] (up -> -down)
        R_l2c = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        T_l2c = make_T(R_l2c, [0.0, 0.0, 0.0])
        theta = camera_heading(T_l2c)
        self.assertAlmostEqual(theta, math.pi / 2.0, places=6)

        # Virtual box at (10, 0, 0) with yaw=0 maps back to (0, 10, 0) with yaw=+pi/2 in nuScenes
        R_pos = rot_z(theta)
        center_n = R_pos @ np.array([10.0, 0.0, 0.0], dtype=np.float64)
        yaw_n = wrap_angle(0.0 + theta)
        self.assertAlmostEqual(float(center_n[0]), 0.0, places=5)
        self.assertAlmostEqual(float(center_n[1]), 10.0, places=5)
        self.assertAlmostEqual(float(center_n[2]), 0.0, places=5)
        self.assertAlmostEqual(yaw_n, math.pi / 2.0, places=5)

    def test_nuscenes_pcd_header_roundtrip(self) -> None:
        pts = np.array(
            [
                [1.0, 2.0, 0.5, 10.0],
                [-3.0, 8.5, -1.2, 42.0],
                [0.0, 15.0, 0.1, 255.0],
            ],
            dtype=np.float32,
        )
        K = np.array([[1266.4, 0.0, 816.2], [0.0, 1266.4, 491.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = make_T(np.eye(3), [0.1, -0.4, -0.3])
        calib = NuScenesFrameCalib(
            lidar_height=1.84,
            sample_token="tok_abc123",
            cameras={"CAM_FRONT": NuScenesCameraCalib(name="CAM_FRONT", K=K, T_lidar_to_cam=T, width=1600, height=900)},
        )
        raw = build_nuscenes_pcd_bytes(pts, calib)
        parsed_calib = parse_nuscenes_pcd_header(raw)
        self.assertIsNotNone(parsed_calib)
        assert parsed_calib is not None
        self.assertEqual(parsed_calib.sample_token, "tok_abc123")
        self.assertAlmostEqual(parsed_calib.lidar_height, 1.84, places=5)
        self.assertIn("CAM_FRONT", parsed_calib.cameras)
        np.testing.assert_allclose(parsed_calib.cameras["CAM_FRONT"].K, K, atol=1e-6)
        np.testing.assert_allclose(parsed_calib.cameras["CAM_FRONT"].T_lidar_to_cam, T, atol=1e-6)

        parsed_pts, _ = parse_pcd_bytes(raw)
        self.assertEqual(parsed_pts.shape, (3, 4))
        np.testing.assert_allclose(parsed_pts, pts, atol=1e-5)
        self.assertIsNone(parsed_calib.T_lidar_to_global)

    def test_nuscenes_pcd_header_keeps_lidar_pose(self) -> None:
        pts = np.zeros((2, 4), dtype=np.float32)
        pose = make_T(rot_z(0.7), [1234.5, -987.25, 1.84])
        calib = NuScenesFrameCalib(lidar_height=1.84, cameras={}, sample_token="tok", T_lidar_to_global=pose)
        raw = build_nuscenes_pcd_bytes(pts, calib)
        self.assertIn(b"# NUSCENES_POSE: ", raw)
        parsed = parse_nuscenes_pcd_header(raw)
        assert parsed is not None
        np.testing.assert_allclose(parsed.T_lidar_to_global, pose, atol=1e-6)

    def test_multicam_zip_context_image_download(self) -> None:
        state = MockCVATState()
        state.add_task(
            task_id=701,
            name="nuScenes MultiCam Mock",
            labels=[{"id": 1, "name": "car", "type": "cuboid"}],
            num_frames=1,
            dimension="3d",
            job_id=7010,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("CAM_FRONT.jpg", make_synthetic_jpeg(320, 180, seed=1))
            zf.writestr("CAM_BACK.jpg", make_synthetic_jpeg(320, 180, seed=2))
        state.context_images[(701, 0)] = buf.getvalue()

        with MockCVATServer(state) as srv, tempfile.TemporaryDirectory() as tmp:
            client = CVATClient(srv.base_url, token="tok", adapter=srv.transport_adapter)
            dl = MediaDownloader(client, max_workers=1)
            res = dl.download_frames(
                701,
                [0],
                Path(tmp),
                is_pointcloud=True,
                frame_names={0: "pointcloud/scene-0061_000.pcd"},
            )
            f0 = res[0]
            self.assertIsNone(f0.error)
            self.assertIsNotNone(f0.context_image_path)
            self.assertIn("CAM_FRONT", f0.context_image_paths)
            self.assertIn("CAM_BACK", f0.context_image_paths)
            self.assertTrue(f0.context_image_paths["CAM_FRONT"].is_file())
            self.assertTrue(f0.context_image_paths["CAM_BACK"].is_file())
            client.close()

    def _one_camera_calib(self) -> NuScenesFrameCalib:
        cam = NuScenesCameraCalib(
            name="CAM_FRONT",
            K=np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]]),
            T_lidar_to_cam=np.eye(4, dtype=np.float64),
        )
        return NuScenesFrameCalib(lidar_height=1.84, cameras={"CAM_FRONT": cam})

    def _track_meta(self) -> TaskMetadata:
        return TaskMetadata(
            task_id=888,
            task_name="nuScenes Track Test",
            data_type=DataType.POINTCLOUD_3D,
            total_frames=2,
            active_frames=[0, 1],
            frame_names={0: "scene_000.pcd", 1: "scene_001.pcd"},
            labels=[CVATLabelInfo(id=1, name="car", type="cuboid")],
        )

if __name__ == "__main__":
    unittest.main()
