"""nuScenes 3D sensor profile: classes, cameras, calibration and its serialization.

nuScenes uses a 360-degree ``LIDAR_TOP`` with six surround cameras and 5-column ``.pcd.bin``
files. Calibration travels with each frame as ``# NUSCENES_*`` comments in the CVAT ``.pcd``
header, or in a sidecar JSON next to the task.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

NUSC_CAMERAS: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

NUSC_DET_CLASSES: List[str] = [
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
]

NUSC_CATEGORY_TO_DET: Dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}

# The 18 long-tail classes of LT3D / AutoExpert (arXiv 2506.02914), in the authors' order.
LT3D_CLASSES: List[str] = [
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "emergency_vehicle",
    "adult",
    "child",
    "police_officer",
    "construction_worker",
    "stroller",
    "personal_mobility",
    "pushable_pullable",
    "debris",
    "traffic_cone",
    "barrier",
]

# nuScenes category -> LT3D class. Not mapped (dropped): wheelchair, bicycle_rack, animal.
NUSC_CATEGORY_TO_LT3D: Dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.ambulance": "emergency_vehicle",
    "vehicle.emergency.police": "emergency_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "adult",
    "human.pedestrian.child": "child",
    "human.pedestrian.police_officer": "police_officer",
    "human.pedestrian.construction_worker": "construction_worker",
    "human.pedestrian.stroller": "stroller",
    "human.pedestrian.personal_mobility": "personal_mobility",
    "movable_object.pushable_pullable": "pushable_pullable",
    "movable_object.debris": "debris",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}

# LT3D class -> nuScenes 10-class detection name. Classes missing here have no 10-class equivalent.
LT3D_TO_DET: Dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "trailer": "trailer",
    "bus": "bus",
    "construction_vehicle": "construction_vehicle",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "adult": "pedestrian",
    "child": "pedestrian",
    "police_officer": "pedestrian",
    "construction_worker": "pedestrian",
    "traffic_cone": "traffic_cone",
    "barrier": "barrier",
}


def quat_to_rot(q_wxyz: List[float] | np.ndarray) -> np.ndarray:
    """Convert quaternion ``[w, x, y, z]`` to a ``(3, 3)`` rotation matrix."""
    w, x, y, z = [float(v) for v in q_wxyz[:4]]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_T(R: np.ndarray, t: List[float] | np.ndarray) -> np.ndarray:
    """Build a ``(4, 4)`` homogeneous rigid transform from ``(3, 3)`` R and ``(3,)`` t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def rot_z(theta: float) -> np.ndarray:
    """Build a ``(3, 3)`` rotation matrix about Z."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def wrap_angle(theta: float) -> float:
    """Wrap angle in radians into ``[-pi, pi]``."""
    return float(math.atan2(math.sin(theta), math.cos(theta)))


@dataclass
class NuScenesCameraCalib:
    """Intrinsic & extrinsic calibration for one nuScenes surround camera."""

    name: str
    K: np.ndarray
    T_lidar_to_cam: np.ndarray
    width: int = 1600
    height: int = 900


@dataclass
class NuScenesFrameCalib:
    """Per-frame nuScenes LIDAR_TOP sensor height and 6-camera calibration."""

    lidar_height: float
    cameras: Dict[str, NuScenesCameraCalib]
    sample_token: str = ""
    T_lidar_to_global: Optional[np.ndarray] = None
    ego_forward_xy: Tuple[float, float] = (0.0, 1.0)
    location: str = ""
    timestamp: int = 0

    def to_json_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "lidar_height": float(self.lidar_height),
            "sample_token": str(self.sample_token),
            "ego_forward_xy": [float(self.ego_forward_xy[0]), float(self.ego_forward_xy[1])],
            "location": str(self.location),
            "timestamp": int(self.timestamp),
            "cameras": {
                cam_name: {
                    "K": cam.K.tolist(),
                    "T_lidar_to_cam": cam.T_lidar_to_cam.tolist(),
                    "width": int(cam.width),
                    "height": int(cam.height),
                }
                for cam_name, cam in self.cameras.items()
            },
        }
        if self.T_lidar_to_global is not None:
            payload["T_lidar_to_global"] = (
                np.asarray(self.T_lidar_to_global, dtype=np.float64).reshape(4, 4).tolist()
            )
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), indent=2)

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> "NuScenesFrameCalib":
        cams: Dict[str, NuScenesCameraCalib] = {}
        for cam_name, cdata in (data.get("cameras") or {}).items():
            cams[cam_name] = NuScenesCameraCalib(
                name=cam_name,
                K=np.asarray(cdata["K"], dtype=np.float64).reshape(3, 3),
                T_lidar_to_cam=np.asarray(cdata["T_lidar_to_cam"], dtype=np.float64).reshape(4, 4),
                width=int(cdata.get("width", 1600)),
                height=int(cdata.get("height", 900)),
            )
        raw_t_l2g = data.get("T_lidar_to_global")
        t_l2g = (
            np.asarray(raw_t_l2g, dtype=np.float64).reshape(4, 4)
            if raw_t_l2g is not None
            else None
        )
        raw_fwd = data.get("ego_forward_xy") or (0.0, 1.0)
        fwd_x, fwd_y = float(raw_fwd[0]), float(raw_fwd[1])
        fwd_norm = math.hypot(fwd_x, fwd_y)
        ego_forward_xy = (fwd_x / fwd_norm, fwd_y / fwd_norm) if fwd_norm > 1e-6 else (0.0, 1.0)
        return cls(
            lidar_height=float(data.get("lidar_height", 1.84)),
            cameras=cams,
            sample_token=str(data.get("sample_token", "")),
            T_lidar_to_global=t_l2g,
            ego_forward_xy=ego_forward_xy,
            location=str(data.get("location", "")),
            timestamp=int(data.get("timestamp", 0)),
        )

    @classmethod
    def from_json(cls, raw_text: str) -> "NuScenesFrameCalib":
        return cls.from_json_dict(json.loads(raw_text))


def build_nuscenes_pcd_bytes(
    points_n4: np.ndarray,
    calib: Optional[NuScenesFrameCalib] = None,
) -> bytes:
    """Serialize ``(N, 4)`` float32 points into binary PCD v0.7 with optional nuScenes calibration comments."""
    pts = np.asarray(points_n4, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) points array, got {pts.shape}.")
    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    elif pts.shape[1] > 4:
        pts = pts[:, :4]
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    n_pts = pts.shape[0]

    comments: List[str] = []
    if calib is not None:
        comments.append(f"# NUSCENES_PROFILE: {calib.sample_token or 'unknown'}")
        comments.append(f"# NUSCENES_LIDAR_HEIGHT: {float(calib.lidar_height):.6f}")
        if calib.T_lidar_to_global is not None:
            # LIDAR_TOP -> global pose, read by the CVAT global map to stack frames.
            pose = np.asarray(calib.T_lidar_to_global, dtype=np.float64).reshape(-1)
            comments.append("# NUSCENES_POSE: " + " ".join(f"{float(v):.12e}" for v in pose))
        for cam_name, cam in calib.cameras.items():
            k_str = " ".join(f"{float(v):.12e}" for v in cam.K.reshape(-1))
            t_str = " ".join(f"{float(v):.12e}" for v in cam.T_lidar_to_cam.reshape(-1))
            comments.append(f"# NUSCENES_K_{cam_name}: {k_str}")
            comments.append(f"# NUSCENES_T_{cam_name}: {t_str}")
            comments.append(f"# NUSCENES_WH_{cam_name}: {int(cam.width)} {int(cam.height)}")
    comment_block = ("\n".join(comments) + "\n") if comments else ""

    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        f"{comment_block}"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n_pts}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n_pts}\n"
        "DATA binary\n"
    ).encode("ascii")
    return header + pts.tobytes()


def parse_nuscenes_pcd_header(raw: bytes) -> Optional[NuScenesFrameCalib]:
    """Parse ``# NUSCENES_*`` comments from a PCD header before ``DATA``."""
    data_idx = -1
    for marker in (b"DATA binary", b"DATA ascii"):
        pos = raw.find(marker)
        if pos >= 0:
            data_idx = pos
            break
    header_bytes = raw[:data_idx] if data_idx >= 0 else raw[:8192]
    header_text = header_bytes.decode("utf-8", errors="ignore")

    is_nusc = False
    sample_token = ""
    lidar_height = 1.84
    pose: Optional[np.ndarray] = None
    ks: Dict[str, np.ndarray] = {}
    ts: Dict[str, np.ndarray] = {}
    whs: Dict[str, Tuple[int, int]] = {}

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if line.startswith("# NUSCENES_PROFILE:"):
            is_nusc = True
            sample_token = line.split(":", 1)[1].strip()
        elif line.startswith("# NUSCENES_LIDAR_HEIGHT:"):
            is_nusc = True
            lidar_height = float(line.split(":", 1)[1].strip())
        elif line.startswith("# NUSCENES_POSE:"):
            is_nusc = True
            vals = [float(x) for x in line.split(":", 1)[1].split()]
            if len(vals) >= 16:
                pose = np.array(vals[:16], dtype=np.float64).reshape(4, 4)
        elif line.startswith("# NUSCENES_K_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_K_") :].split(":", 1)
            ks[cam_part.strip()] = np.array([float(x) for x in vals_str.split()], dtype=np.float64).reshape(3, 3)
        elif line.startswith("# NUSCENES_T_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_T_") :].split(":", 1)
            ts[cam_part.strip()] = np.array([float(x) for x in vals_str.split()], dtype=np.float64).reshape(4, 4)
        elif line.startswith("# NUSCENES_WH_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_WH_") :].split(":", 1)
            w_s, h_s = vals_str.split()[:2]
            whs[cam_part.strip()] = (int(w_s), int(h_s))

    if not is_nusc:
        return None

    cameras: Dict[str, NuScenesCameraCalib] = {}
    for cam_name in sorted(set(ks) & set(ts)):
        w, h = whs.get(cam_name, (1600, 900))
        cameras[cam_name] = NuScenesCameraCalib(
            name=cam_name,
            K=ks[cam_name],
            T_lidar_to_cam=ts[cam_name],
            width=w,
            height=h,
        )
    return NuScenesFrameCalib(
        lidar_height=lidar_height,
        cameras=cameras,
        sample_token=sample_token,
        T_lidar_to_global=pose,
    )


def load_nuscenes_sidecar_index(project_root: Path) -> Dict[str, str]:
    """Load ``datasets/nuscenes_cvat/calib_index.json`` if present."""
    index_path = project_root / "datasets" / "nuscenes_cvat" / "calib_index.json"
    if not index_path.is_file():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to parse nuScenes calib_index.json: %s", exc)
        return {}


def load_nuscenes_sidecar(project_root: Path, frame_stem: str) -> Optional[NuScenesFrameCalib]:
    """Load per-frame nuScenes calibration from ``datasets/nuscenes_cvat/calib_index.json``."""
    index = load_nuscenes_sidecar_index(project_root)
    rel = index.get(frame_stem)
    if not rel:
        return None
    calib_file = Path(rel)
    if not calib_file.is_absolute():
        calib_file = project_root / "datasets" / "nuscenes_cvat" / calib_file
    if not calib_file.is_file():
        return None
    try:
        return NuScenesFrameCalib.from_json(calib_file.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load nuScenes sidecar calib %s: %s", calib_file, exc)
        return None


def camera_heading(T_lidar_to_cam: np.ndarray) -> float:
    """Compute camera optical axis azimuth angle ``theta`` in the LiDAR XY plane."""
    R = np.asarray(T_lidar_to_cam[:3, :3], dtype=np.float64)
    forward_lidar = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return float(math.atan2(forward_lidar[1], forward_lidar[0]))
