"""Global-frame 3D multi-object tracker, RTS smoother, and strict non-overlap NMS for nuScenes.

Designed to solve three nuScenes sequence artifacts without using any Ground Truth:
1. Overlapping / stacked vehicles on the same physical car -> strict BEV IoU & IoS NMS + track deduplication.
2. Frame-to-frame yaw jumping (90°/180° flips) on parked or slow vehicles -> global circular axial consensus.
3. Short-term occlusion drops -> Hungarian association, Rauch-Tung-Striebel Kalman smoother, and short-gap fill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.exceptions import CancelledError, ConfigurationError
from app.modules.lidar_3d.nuscenes_profile import NuScenesFrameCalib, wrap_angle
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)

if TYPE_CHECKING:
    from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig
    from app.modules.lidar_3d.virtual_expert import ExpertAnswer, VirtualExpert

RIGID_VEHICLE_CLASSES = ("car", "truck", "bus", "trailer", "construction_vehicle")
TWO_WHEELER_CLASSES = ("bicycle", "motorcycle")
SMALL_VRU_CLASSES = ("pedestrian", "traffic_cone", "barrier")
VRU_BRANCH_CLASSES = ("pedestrian", "bicycle", "motorcycle", "traffic_cone")

# A VLM heading further than this from the LiDAR axis (mod pi) disagrees with it: keep the old sign, flag REVIEW.
VLM_AXIS_TOL_RAD = math.radians(45.0)
# Below this smoothed speed the velocity says nothing about the heading (same gate as the yaw alignment).
MOVING_SPEED_MPS = 0.65

CLASS_RANGE_LIMIT_M: Dict[str, float] = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 40.0,
    "barrier": 30.0,
}


@dataclass
class FrameCandidate3D:
    """Single-frame 3D detection before sequence-level tracking refinement."""

    cls_type: str
    box7: np.ndarray  # [cx, cy, cz, l, w, h, yaw] in LIDAR_TOP frame
    score2d: float
    fused_conf: float
    reproj_iou: float
    num_pts: int
    valid_kpts: int
    yaw_source: str
    flag_color: str
    branch_attr: str
    camera: str
    is_monocular: bool = False
    vlm_view: str = ""  # view label the virtual expert gave the track, "" when not asked


def bev_oriented_overlap(b1: Sequence[float], b2: Sequence[float]) -> Tuple[float, float]:
    """Compute oriented BEV `(IoU, IoS)` where `IoS = inter_area / min(area1, area2)`."""
    dx = float(b1[0]) - float(b2[0])
    dy = float(b1[1]) - float(b2[1])
    max_r = 0.5 * (
        math.hypot(float(b1[3]), float(b1[4])) + math.hypot(float(b2[3]), float(b2[4]))
    )
    if math.hypot(dx, dy) > max_r + 1e-4:
        return 0.0, 0.0

    r1 = ((float(b1[0]), float(b1[1])), (float(b1[3]), float(b1[4])), math.degrees(float(b1[6])))
    r2 = ((float(b2[0]), float(b2[1])), (float(b2[3]), float(b2[4])), math.degrees(float(b2[6])))
    inter_area = 0.0
    try:
        res_type, inter_pts = cv2.rotatedRectangleIntersection(r1, r2)
        if res_type != cv2.INTERSECT_NONE and inter_pts is not None and len(inter_pts) >= 3:
            inter_area = float(cv2.contourArea(cv2.convexHull(inter_pts)))
    except Exception:
        inter_area = 0.0

    if inter_area <= 0.0:
        return 0.0, 0.0
    a1 = max(1e-6, float(b1[3]) * float(b1[4]))
    a2 = max(1e-6, float(b2[3]) * float(b2[4]))
    iou = float(inter_area / max(1e-6, a1 + a2 - inter_area))
    ios = float(inter_area / min(a1, a2))
    return iou, ios


def point_in_obb_2d(px: float, py: float, box7: Sequence[float], shrink: float = 0.92) -> bool:
    """Return True if 2D point `(px, py)` falls inside the rotated footprint of `box7`."""
    cx, cy = float(box7[0]), float(box7[1])
    hl = 0.5 * float(box7[3]) * float(shrink)
    hw = 0.5 * float(box7[4]) * float(shrink)
    yaw = float(box7[6])
    dx = float(px) - cx
    dy = float(py) - cy
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= hl and abs(ly) <= hw


def apply_strict_non_overlap_nms(
    candidates: List[FrameCandidate3D],
    config: Optional["NuScenesPipelineConfig"] = None,
    track_hits: Optional[Sequence[int]] = None,
) -> Tuple[List[FrameCandidate3D], List[int]]:
    """Physical non-overlap NMS eliminating stacked cars and inside-car false pedestrians.

    Returns `(kept_candidates, kept_original_indices)`.
    """
    if not candidates:
        return [], []

    nms_iou_same = float(getattr(config, "nms_bev_iou_same", 0.08))
    nms_ios_same = float(getattr(config, "nms_bev_ios_same", 0.22))
    nms_iou_cross = float(getattr(config, "nms_bev_iou_cross", 0.08))
    nms_ios_cross = float(getattr(config, "nms_bev_ios_cross", 0.25))

    def _priority(idx: int) -> Tuple[int, float]:
        c = candidates[idx]
        hits = track_hits[idx] if track_hits is not None else 1
        track_bonus = 0.15 if hits >= 2 else 0.0
        lidar_tier = 0 if c.is_monocular else 1
        return (lidar_tier, float(c.fused_conf) + track_bonus)

    order = sorted(range(len(candidates)), key=_priority, reverse=True)
    kept: List[FrameCandidate3D] = []
    kept_indices: List[int] = []

    for idx in order:
        c = candidates[idx]
        c_cls = c.cls_type
        c_box = c.box7
        suppressed = False

        for k in kept:
            k_cls = k.cls_type
            k_box = k.box7
            iou, ios = bev_oriented_overlap(c_box, k_box)

            if c_cls in RIGID_VEHICLE_CLASSES and k_cls in RIGID_VEHICLE_CLASSES:
                if c_cls == k_cls:
                    if iou >= nms_iou_same or ios >= nms_ios_same:
                        suppressed = True
                        break
                else:
                    if iou >= nms_iou_cross or ios >= nms_ios_cross:
                        suppressed = True
                        break
            elif c_cls in TWO_WHEELER_CLASSES and k_cls in TWO_WHEELER_CLASSES:
                if iou >= 0.15 or ios >= 0.35:
                    suppressed = True
                    break
            elif c_cls in SMALL_VRU_CLASSES and k_cls in RIGID_VEHICLE_CLASSES:
                if point_in_obb_2d(float(c_box[0]), float(c_box[1]), k_box, shrink=0.92) or ios >= 0.50:
                    suppressed = True
                    break
            elif c_cls in SMALL_VRU_CLASSES and k_cls == c_cls:
                center_d = math.hypot(float(c_box[0] - k_box[0]), float(c_box[1] - k_box[1]))
                if iou >= 0.20 or ios >= 0.45 or (c_cls in ("pedestrian", "traffic_cone") and center_d < 0.40):
                    suppressed = True
                    break

        if not suppressed:
            kept.append(c)
            kept_indices.append(idx)

    return kept, kept_indices


def _class_group(cls_type: str) -> str:
    if cls_type in RIGID_VEHICLE_CLASSES:
        return "vehicle"
    if cls_type in TWO_WHEELER_CLASSES:
        return "two_wheeler"
    return cls_type


def _group_gate_m(grp: str) -> float:
    if grp == "vehicle":
        return 3.5
    if grp == "two_wheeler":
        return 2.2
    if grp == "pedestrian":
        return 1.5
    return 1.2


@dataclass(frozen=True)
class _StaticFirstParams:
    """Gates of the static-first association, in metres along / across the object's axis.

    Static gates come from the spread of raw detections around a parked object's median on
    nuScenes mini (vehicles: p95 1.5 m along, 1.1 m across); a parked neighbour sits 5-8 m
    away along the row, so the static gate never reaches it.
    """

    static_along: float
    static_across: float
    moving_along: float
    moving_across: float
    max_speed_mps: float  # fastest plausible motion for the first moving link
    init_max_lateral_m: float  # off-axis slack of that first link
    init_max_axis_deg: float  # angle between the motion and the box axis
    switch_min_disp_m: float  # a static-mode track turns moving past this fitted displacement...
    switch_min_speed_mps: float  # ...at this speed or faster


STATIC_FIRST_PARAMS: Dict[str, _StaticFirstParams] = {
    "vehicle": _StaticFirstParams(2.0, 1.4, 3.0, 1.6, 20.0, 1.2, 20.0, 1.2, 0.6),
    "two_wheeler": _StaticFirstParams(1.3, 1.0, 2.2, 1.2, 12.0, 0.9, 25.0, 1.0, 0.6),
}


def _obs_time_s(o: "_TrackObs") -> float:
    return float(o.timestamp) * 1e-6 if o.timestamp > 0 else 0.5 * float(o.frame_idx)


def _axis_yaw(yaws: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted mean heading axis (mod pi) of `yaws`."""
    w = np.asarray(weights, dtype=np.float64)
    y = np.asarray(yaws, dtype=np.float64)
    c2 = float(np.sum(w * np.cos(2.0 * y)))
    s2 = float(np.sum(w * np.sin(2.0 * y)))
    if abs(c2) + abs(s2) <= 1e-9:
        return float(y[-1]) if len(y) else 0.0
    return 0.5 * math.atan2(s2, c2)


def _axis_offsets(dxy: np.ndarray, axis: float) -> Tuple[float, float]:
    """|along|, |across| components of `dxy` relative to the axis yaw."""
    c, s = math.cos(axis), math.sin(axis)
    return abs(c * float(dxy[0]) + s * float(dxy[1])), abs(-s * float(dxy[0]) + c * float(dxy[1]))


def _axis_angle_diff(a: float, b: float) -> float:
    """Angle between two axes (mod pi), in [0, pi/2]."""
    d = abs(wrap_angle(float(a) - float(b))) % math.pi
    return min(d, math.pi - d)


def vlm_hidden_size(cls_type: str, view: str, lw: Tuple[float, float], vlm_lwh: Sequence[float]) -> Tuple[float, float]:
    """(l, w) with the side the camera cannot see taken from the VLM when it is longer, clamped by limits.py.

    Seen from the front or rear, LiDAR misses the length; seen from a side, the width.
    """
    from app.modules.lidar_3d.tools.limits import class_limits  # lazy: limits -> qc_rules -> this module

    idx = {"front": 0, "rear": 0, "left_side": 1, "right_side": 1}.get(view)
    if idx is None:
        return lw
    lim = class_limits(cls_type)
    if lim is None:
        raise ValueError(f"No size limits for class {cls_type!r}")
    out = list(lw)
    lo, hi = lim[idx]
    out[idx] = max(out[idx], min(max(float(vlm_lwh[idx]), lo), hi))
    return out[0], out[1]


def grow_away_from_sensor(box_g: np.ndarray, lw: Tuple[float, float], sensor_xy: np.ndarray) -> np.ndarray:
    """Box resized to `lw`, the centre moved so the face nearest the sensor stays where LiDAR saw it."""
    out = box_g.copy()
    yaw = float(box_g[6])
    for idx, u in ((0, np.array([math.cos(yaw), math.sin(yaw)])), (1, np.array([-math.sin(yaw), math.cos(yaw)]))):
        grow = float(lw[idx]) - float(box_g[3 + idx])
        side = 1.0 if float(np.dot(box_g[:2] - sensor_xy, u)) >= 0.0 else -1.0
        out[:2] += side * u * grow / 2.0
        out[3 + idx] = float(lw[idx])
    return out


def box_lidar_to_global(box7: Sequence[float], T_l2g: np.ndarray) -> np.ndarray:
    """Convert `[cx, cy, cz, l, w, h, yaw]` from LIDAR_TOP to global frame."""
    c_l = np.array([float(box7[0]), float(box7[1]), float(box7[2]), 1.0], dtype=np.float64)
    c_g = (T_l2g @ c_l)[:3]
    yaw = float(box7[6])
    h_l = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    h_g = T_l2g[:3, :3] @ h_l
    yaw_g = wrap_angle(math.atan2(float(h_g[1]), float(h_g[0])))
    return np.array(
        [c_g[0], c_g[1], c_g[2], float(box7[3]), float(box7[4]), float(box7[5]), yaw_g],
        dtype=np.float64,
    )


def box_global_to_lidar(box7_g: Sequence[float], T_g2l: np.ndarray) -> np.ndarray:
    """Convert `[cx, cy, cz, l, w, h, yaw]` from global frame to LIDAR_TOP frame."""
    c_g = np.array([float(box7_g[0]), float(box7_g[1]), float(box7_g[2]), 1.0], dtype=np.float64)
    c_l = (T_g2l @ c_g)[:3]
    yaw_g = float(box7_g[6])
    h_g = np.array([math.cos(yaw_g), math.sin(yaw_g), 0.0], dtype=np.float64)
    h_l = T_g2l[:3, :3] @ h_g
    yaw_l = wrap_angle(math.atan2(float(h_l[1]), float(h_l[0])))
    return np.array(
        [c_l[0], c_l[1], c_l[2], float(box7_g[3]), float(box7_g[4]), float(box7_g[5]), yaw_l],
        dtype=np.float64,
    )


def rts_smooth(
    obs_xy: np.ndarray,
    dt_list: Sequence[float],
    meas_std: float = 0.35,
    accel_std: float = 1.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """2D constant-velocity Kalman Filter + Rauch-Tung-Striebel backward smoother."""
    n = len(obs_xy)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    if n == 1:
        return obs_xy.astype(np.float64).copy(), np.zeros((1, 2), dtype=np.float64)

    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.diag([meas_std ** 2, meas_std ** 2])
    I4 = np.eye(4, dtype=np.float64)

    dt1 = float(np.clip(dt_list[1], 0.1, 2.5))
    vx0 = float(obs_xy[1, 0] - obs_xy[0, 0]) / dt1
    vy0 = float(obs_xy[1, 1] - obs_xy[0, 1]) / dt1
    x = np.array([float(obs_xy[0, 0]), float(obs_xy[0, 1]), vx0, vy0], dtype=np.float64)
    P = np.diag([0.5, 0.5, 2.5, 2.5]).astype(np.float64)

    x_filt = np.zeros((n, 4), dtype=np.float64)
    P_filt = np.zeros((n, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n, 4), dtype=np.float64)
    P_pred = np.zeros((n, 4, 4), dtype=np.float64)
    F_list = np.zeros((n, 4, 4), dtype=np.float64)

    x_filt[0] = x
    P_filt[0] = P

    sigma2 = accel_std ** 2
    for k in range(1, n):
        dt = float(np.clip(dt_list[k], 0.1, 2.5))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        G = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        Q = G @ (sigma2 * np.eye(2, dtype=np.float64)) @ G.T

        xp = F @ x
        Pp = F @ P @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp
        F_list[k] = F

        z = obs_xy[k].astype(np.float64)
        y_res = z - (H @ xp)
        S = H @ Pp @ H.T + R
        K = Pp @ H.T @ np.linalg.inv(S)
        x = xp + K @ y_res
        I_KH = I4 - K @ H
        P = I_KH @ Pp @ I_KH.T + K @ R @ K.T

        x_filt[k] = x
        P_filt[k] = P

    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for k in range(n - 2, -1, -1):
        F_next = F_list[k + 1]
        C = P_filt[k] @ F_next.T @ np.linalg.inv(P_pred[k + 1])
        x_sm[k] = x_filt[k] + C @ (x_sm[k + 1] - x_pred[k + 1])
        P_sm[k] = P_filt[k] + C @ (P_sm[k + 1] - P_pred[k + 1]) @ C.T

    return x_sm[:, :2], x_sm[:, 2:4]


def _weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float = 0.5) -> float:
    """Return weighted quantile `q` (in [0, 1]) of `values`."""
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.asarray(weights, dtype=np.float64)
    if len(arr_v) == 0:
        return 0.0
    q_clamped = float(np.clip(q, 0.0, 1.0))
    if len(arr_v) == 1 or float(np.sum(arr_w)) <= 1e-9:
        return float(np.quantile(arr_v, q_clamped))
    order = np.argsort(arr_v)
    v_s = arr_v[order]
    w_s = np.maximum(1e-6, arr_w[order])
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, q_clamped * float(cum[-1])))
    idx = min(max(0, idx), len(v_s) - 1)
    return float(v_s[idx])


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    return _weighted_quantile(values, weights, q=0.5)


def _interp_angle(a0: float, a1: float, alpha: float) -> float:
    diff = wrap_angle(float(a1) - float(a0))
    return wrap_angle(float(a0) + float(alpha) * diff)


@dataclass
class _TrackObs:
    seq_pos: int
    frame_idx: int
    timestamp: int
    box7_g: np.ndarray
    cand: FrameCandidate3D
    weight: float


@dataclass
class _TrackRecord:
    track_id: int
    cls_group: str
    obs: List[_TrackObs] = field(default_factory=list)
    missed_frames: int = 0
    vel_g: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    consensus_cls: str = ""
    total_weight: float = 0.0
    refined_by_seqpos: Dict[int, Tuple[np.ndarray, FrameCandidate3D, bool]] = field(
        default_factory=dict
    )
    # Static-first association: "static" tracks are matched around a fixed world anchor with
    # no velocity; "moving" tracks are predicted with a constant-velocity fit. Empty for
    # groups tracked by the legacy single-stage association.
    mode: str = ""

    def anchor_xy(self) -> np.ndarray:
        xy = np.asarray([o.box7_g[:2] for o in self.obs], dtype=np.float64)
        w = [o.weight for o in self.obs]
        return np.array([_weighted_median(xy[:, 0], w), _weighted_median(xy[:, 1], w)])

    def axis(self) -> float:
        return _axis_yaw([o.box7_g[6] for o in self.obs], [o.weight for o in self.obs])

    def cv_fit(self, last_n: int = 0) -> Tuple[np.ndarray, np.ndarray, float]:
        """Least-squares constant-velocity fit of the (last `last_n`) observations.

        Returns (velocity xy, position xy at the last observation, median residual).
        """
        obs = self.obs[-last_n:] if last_n > 0 else self.obs
        t = np.asarray([_obs_time_s(o) for o in obs], dtype=np.float64)
        xy = np.asarray([o.box7_g[:2] for o in obs], dtype=np.float64)
        if len(obs) < 2 or float(np.ptp(t)) < 1e-3:
            return np.zeros(2), xy[-1].copy(), 0.0
        A = np.stack([t - t[-1], np.ones_like(t)], axis=1)
        coef, *_ = np.linalg.lstsq(A, xy, rcond=None)
        resid = np.linalg.norm(xy - A @ coef, axis=1)
        return coef[0], coef[1], float(np.median(resid))


def _sensor_xy(calib: NuScenesFrameCalib) -> np.ndarray:
    if calib.T_lidar_to_global is None:
        raise ValueError(f"Sample {calib.sample_token}: no LiDAR pose to place the resized box")
    return np.asarray(calib.T_lidar_to_global, dtype=np.float64)[:2, 3]


class NuScenesGlobalTracker:
    """Global-frame Hungarian tracker with RTS smoothing, static yaw locking & gap fill."""

    def __init__(
        self, config: Optional["NuScenesPipelineConfig"] = None, expert: Optional["VirtualExpert"] = None
    ) -> None:
        self.config = config
        from app.modules.lidar_3d.virtual_expert import VLM_MODES  # lazy: import cycle via qc_rules

        self.vlm_mode = str(getattr(config, "vlm_mode", "off"))
        if self.vlm_mode not in VLM_MODES:
            raise ConfigurationError(f"vlm_mode must be one of {VLM_MODES}, got {self.vlm_mode!r}")
        if self.vlm_mode != "off" and expert is None:
            raise ConfigurationError(f"vlm_mode={self.vlm_mode!r} needs a virtual expert")
        self.expert = expert if self.vlm_mode != "off" else None
        self.max_track_age = int(getattr(config, "max_track_age", 3))
        self.static_disp_thresh_m = float(getattr(config, "static_disp_thresh_m", 0.80))
        self.static_speed_thresh_mps = float(getattr(config, "static_speed_thresh_mps", 0.45))
        self.gap_fill_max_frames = int(getattr(config, "gap_fill_max_frames", 2))
        self.single_frame_min_conf = float(getattr(config, "single_frame_min_conf", 0.34))
        self.max_vehicle_yaw_rate_deg = float(getattr(config, "max_vehicle_yaw_rate_deg", 25.0))
        self.include_heading_pointer = bool(getattr(config, "include_heading_pointer", False))
        self.static_first = bool(getattr(config, "tracker_static_first", True))

    @staticmethod
    def _obs_weight(cand: FrameCandidate3D) -> float:
        n_pts = max(0, int(cand.num_pts))
        if cand.cls_type in RIGID_VEHICLE_CLASSES:
            pts_term = 0.5 + min(math.log1p(n_pts), 8.5) * 0.55
            iou_term = (
                0.55 + 0.45 * float(cand.reproj_iou)
                if (n_pts >= 100 and not cand.is_monocular)
                else 0.25 + float(cand.reproj_iou)
            )
            w = iou_term * pts_term * (0.4 + float(cand.fused_conf))
        else:
            w = (
                (0.25 + float(cand.reproj_iou))
                * (0.5 + min(n_pts, 80) / 40.0)
                * (0.4 + float(cand.fused_conf))
            )
        if cand.is_monocular:
            w *= 0.25
        return max(0.05, float(w))

    @staticmethod
    def _dt_seconds(t_prev: int, t_curr: int, f_prev: int, f_curr: int) -> float:
        if t_prev > 0 and t_curr > t_prev:
            return float(np.clip((t_curr - t_prev) * 1e-6, 0.1, 3.0))
        return float(np.clip(0.5 * max(1, f_curr - f_prev), 0.1, 3.0))

    def _associate_sequence(
        self,
        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]],
    ) -> List[_TrackRecord]:
        active: List[_TrackRecord] = []
        finished: List[_TrackRecord] = []
        next_tid = 1
        # World boxes of every frame up front: the static-first matcher looks one frame ahead.
        boxes_by_pos: List[List[np.ndarray]] = []
        for _fidx, calib, cands in frame_records:
            T_l2g = (
                np.asarray(calib.T_lidar_to_global, dtype=np.float64)
                if calib.T_lidar_to_global is not None
                else np.eye(4, dtype=np.float64)
            )
            boxes_by_pos.append([box_lidar_to_global(c.box7, T_l2g) for c in cands])

        for seq_pos, (fidx, calib, cands) in enumerate(frame_records):
            ts = int(calib.timestamp)
            det_boxes_g = boxes_by_pos[seq_pos]
            matched_det_indices = set()
            matched_tr_ids = set()

            # Hungarian matching per compatible class group
            groups = sorted({_class_group(c.cls_type) for c in cands} | {t.cls_group for t in active})
            for grp in groups:
                tr_indices = [i for i, t in enumerate(active) if t.cls_group == grp]
                det_indices = [j for j, c in enumerate(cands) if _class_group(c.cls_type) == grp]
                if not tr_indices or not det_indices:
                    continue
                if self.static_first and grp in STATIC_FIRST_PARAMS:
                    lookahead: Optional[Tuple[List[np.ndarray], int, int]] = None
                    if seq_pos + 1 < len(frame_records):
                        nxt_fidx, nxt_calib, nxt_cands = frame_records[seq_pos + 1]
                        lookahead = (
                            [
                                b
                                for b, c in zip(boxes_by_pos[seq_pos + 1], nxt_cands)
                                if _class_group(c.cls_type) == grp
                            ],
                            int(nxt_calib.timestamp),
                            nxt_fidx,
                        )
                    pairs = self._match_static_first(
                        [active[i] for i in tr_indices],
                        det_indices,
                        det_boxes_g,
                        ts,
                        fidx,
                        STATIC_FIRST_PARAMS[grp],
                        lookahead,
                    )
                else:
                    pairs = self._match_legacy(
                        [active[i] for i in tr_indices], det_indices, det_boxes_g, ts, fidx, grp
                    )
                for tr, dj in pairs:
                    self._append_obs(tr, seq_pos, fidx, ts, det_boxes_g[dj], cands[dj])
                    matched_det_indices.add(dj)
                    matched_tr_ids.add(tr.track_id)

            still_active: List[_TrackRecord] = []
            for tr in active:
                if tr.track_id in matched_tr_ids:
                    still_active.append(tr)
                    continue
                tr.missed_frames += 1
                # A settled static track keeps its anchor through longer occlusions: its gate
                # does not grow, so waiting costs nothing.
                max_age = self.max_track_age
                if tr.mode == "static" and len(tr.obs) >= 3:
                    max_age *= 2
                if tr.missed_frames <= max_age:
                    still_active.append(tr)
                else:
                    finished.append(tr)

            for dj, cand in enumerate(cands):
                if dj in matched_det_indices:
                    continue
                grp = _class_group(cand.cls_type)
                tr = _TrackRecord(
                    track_id=next_tid,
                    cls_group=grp,
                    obs=[
                        _TrackObs(
                            seq_pos=seq_pos,
                            frame_idx=fidx,
                            timestamp=ts,
                            box7_g=det_boxes_g[dj],
                            cand=cand,
                            weight=self._obs_weight(cand),
                        )
                    ],
                    mode="static" if (self.static_first and grp in STATIC_FIRST_PARAMS) else "",
                )
                next_tid += 1
                still_active.append(tr)
            active = still_active

        finished.extend(active)
        return finished

    def _append_obs(
        self,
        tr: _TrackRecord,
        seq_pos: int,
        fidx: int,
        ts: int,
        b_g: np.ndarray,
        cand: FrameCandidate3D,
    ) -> None:
        prev_obs = tr.obs[-1]
        dt_obs = self._dt_seconds(prev_obs.timestamp, ts, prev_obs.frame_idx, fidx)
        v_inst = (b_g[:2] - prev_obs.box7_g[:2]) / max(0.1, dt_obs)
        tr.vel_g = 0.65 * v_inst + 0.35 * tr.vel_g if len(tr.obs) >= 2 else v_inst
        tr.obs.append(
            _TrackObs(
                seq_pos=seq_pos,
                frame_idx=fidx,
                timestamp=ts,
                box7_g=b_g,
                cand=cand,
                weight=self._obs_weight(cand),
            )
        )
        tr.missed_frames = 0
        params = STATIC_FIRST_PARAMS.get(tr.cls_group)
        if tr.mode == "static" and params is not None and len(tr.obs) >= 4:
            # A slow mover stays inside the static gate for a few frames: switch it to moving
            # once a constant-velocity fit explains the drift much better than a fixed point.
            vel, _pos, cv_resid = tr.cv_fit()
            span_t = _obs_time_s(tr.obs[-1]) - _obs_time_s(tr.obs[0])
            speed = float(np.linalg.norm(vel))
            anchor = tr.anchor_xy()
            static_resid = float(
                np.median([np.linalg.norm(o.box7_g[:2] - anchor) for o in tr.obs])
            )
            if (
                speed >= params.switch_min_speed_mps
                and speed * span_t >= params.switch_min_disp_m
                and cv_resid < 0.5 * static_resid
            ):
                tr.mode = "moving"

    def _match_legacy(
        self,
        tracks: List[_TrackRecord],
        det_indices: List[int],
        det_boxes_g: List[np.ndarray],
        ts: int,
        fidx: int,
        grp: str,
    ) -> List[Tuple[_TrackRecord, int]]:
        """Single-stage matching around a velocity prediction (pedestrians, cones, barriers)."""
        base_gate = _group_gate_m(grp)
        cost_mat = np.full((len(tracks), len(det_indices)), 1e6, dtype=np.float64)
        for r_i, tr in enumerate(tracks):
            last_obs = tr.obs[-1]
            dt_tr = self._dt_seconds(last_obs.timestamp, ts, last_obs.frame_idx, fidx)
            pred_box = last_obs.box7_g.copy()
            pred_box[:2] = last_obs.box7_g[:2] + tr.vel_g * dt_tr
            gate = base_gate * (1.0 + 0.35 * tr.missed_frames)
            for c_j, dj in enumerate(det_indices):
                d_box = det_boxes_g[dj]
                dist = float(np.linalg.norm(d_box[:2] - pred_box[:2]))
                if dist <= gate:
                    iou_g, _ = bev_oriented_overlap(d_box, pred_box)
                    cost_mat[r_i, c_j] = dist - 1.5 * iou_g
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        return [
            (tracks[r_i], det_indices[c_j])
            for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist())
            if cost_mat[r_i, c_j] < 1e5
        ]

    @staticmethod
    def _gate_r(xy: np.ndarray, centre: np.ndarray, axis: float, g_along: float, g_across: float) -> float:
        """Distance of `xy` from `centre` in gate units (1.0 = on the gate's edge)."""
        along, across = _axis_offsets(xy - centre, axis)
        return math.hypot(along / g_along, across / g_across)

    def _match_static_first(
        self,
        tracks: List[_TrackRecord],
        det_indices: List[int],
        det_boxes_g: List[np.ndarray],
        ts: int,
        fidx: int,
        params: _StaticFirstParams,
        lookahead: Optional[Tuple[List[np.ndarray], int, int]] = None,
    ) -> List[Tuple[_TrackRecord, int]]:
        """Two-stage matching for vehicles and two-wheelers.

        Stage 1: every track against every detection. A static track is predicted at its anchor
        (weighted median of its observations) with a fixed gate along / across its axis, so
        sensor noise and missed frames never push it onto a neighbouring parked object. A
        moving track is predicted with a constant-velocity fit of its last observations.
        Stage 2: a young static track still unmatched may take its first moving step: a leftover
        detection ahead along the box axis, within `max_speed_mps`. From one frame, parked cars
        in a row look the same (the next car sits ahead on the axis), so the step must also be
        backed by the next frame (`lookahead`: its boxes of this group, timestamp, frame index;
        see `_step_confirmed`).
        """
        pairs: List[Tuple[_TrackRecord, int]] = []
        cost_mat = np.full((len(tracks), len(det_indices)), 1e6, dtype=np.float64)
        for r_i, tr in enumerate(tracks):
            last_obs = tr.obs[-1]
            dt_tr = self._dt_seconds(last_obs.timestamp, ts, last_obs.frame_idx, fidx)
            if tr.mode == "moving":
                vel, pos, _ = tr.cv_fit(last_n=4)
                pred_xy = pos + vel * dt_tr
                speed = float(np.linalg.norm(vel))
                axis = math.atan2(float(vel[1]), float(vel[0])) if speed >= 1.0 else tr.axis()
                grow = 1.0 + 0.35 * tr.missed_frames
                g_along, g_across = params.moving_along * grow, params.moving_across * grow
            else:
                pred_xy = tr.anchor_xy()
                axis = tr.axis()
                # One observation is a noisier anchor than a median.
                grow = 1.2 if len(tr.obs) == 1 else 1.0
                g_along, g_across = params.static_along * grow, params.static_across * grow
            pred_box = last_obs.box7_g.copy()
            pred_box[:2] = pred_xy
            for c_j, dj in enumerate(det_indices):
                d_box = det_boxes_g[dj]
                r = self._gate_r(d_box[:2], pred_xy, axis, g_along, g_across)
                if r <= 1.0:
                    iou_g, _ = bev_oriented_overlap(d_box, pred_box)
                    cost_mat[r_i, c_j] = r - 0.5 * iou_g
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        used_tr, used_det = set(), set()
        for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
            if cost_mat[r_i, c_j] < 1e5:
                pairs.append((tracks[r_i], det_indices[c_j]))
                used_tr.add(r_i)
                used_det.add(c_j)

        # Stage 2: first moving step of a young static track.
        cand_tr = [
            r_i
            for r_i, tr in enumerate(tracks)
            if r_i not in used_tr and tr.mode == "static" and len(tr.obs) <= 3 and tr.missed_frames <= 1
        ]
        cand_det = [c_j for c_j in range(len(det_indices)) if c_j not in used_det]
        if not cand_tr or not cand_det:
            return pairs
        max_axis = math.radians(params.init_max_axis_deg)
        init_cost = np.full((len(cand_tr), len(cand_det)), 1e6, dtype=np.float64)
        for a, r_i in enumerate(cand_tr):
            tr = tracks[r_i]
            last_obs = tr.obs[-1]
            dt_tr = self._dt_seconds(last_obs.timestamp, ts, last_obs.frame_idx, fidx)
            axis = tr.axis()
            anchor = tr.anchor_xy()
            for b, c_j in enumerate(cand_det):
                d_box = det_boxes_g[det_indices[c_j]]
                dxy = d_box[:2] - last_obs.box7_g[:2]
                dist = float(np.linalg.norm(dxy))
                if dist / dt_tr > params.max_speed_mps or dist < params.static_along:
                    continue
                if _axis_angle_diff(float(d_box[6]), axis) > max_axis:
                    continue
                if _axis_angle_diff(math.atan2(float(dxy[1]), float(dxy[0])), axis) > max_axis:
                    continue
                _along, across = _axis_offsets(dxy, axis)
                if across > params.init_max_lateral_m:
                    continue
                if lookahead is not None and not self._step_confirmed(
                    lookahead, anchor, d_box[:2], dxy / dt_tr, axis, ts, fidx, params
                ):
                    continue
                init_cost[a, b] = across + 0.02 * dist
        row_ind, col_ind = linear_sum_assignment(init_cost)
        for a, b in zip(row_ind.tolist(), col_ind.tolist()):
            if init_cost[a, b] < 1e5:
                tr = tracks[cand_tr[a]]
                tr.mode = "moving"
                pairs.append((tr, det_indices[cand_det[b]]))
        return pairs

    def _step_confirmed(
        self,
        lookahead: Tuple[List[np.ndarray], int, int],
        anchor: np.ndarray,
        det_xy: np.ndarray,
        vel: np.ndarray,
        axis: float,
        ts: int,
        fidx: int,
        params: _StaticFirstParams,
    ) -> bool:
        """Does the next frame back a first moving step from `anchor` to `det_xy`?

        Each next-frame box is explained by the closer of three hypotheses: the track's object
        parked at `anchor`, the detection's object parked at `det_xy`, or one object moving on
        at `vel`. The step stands when some box is best explained by the motion and none by
        either object staying put. Parked cars in a row fail it: both get detected again.
        """
        nxt_boxes, nxt_ts, nxt_fidx = lookahead
        pred_next = det_xy + vel * self._dt_seconds(ts, nxt_ts, fidx, nxt_fidx)
        supported = False
        for b in nxt_boxes:
            r_move = self._gate_r(b[:2], pred_next, axis, params.moving_along, params.moving_across)
            r_stay = min(
                self._gate_r(b[:2], anchor, axis, params.static_along, params.static_across),
                self._gate_r(b[:2], det_xy, axis, params.static_along, params.static_across),
            )
            if r_stay <= 1.0 and r_stay < r_move:
                return False
            if r_move <= 1.0 and r_move <= r_stay:
                supported = True
        return supported

    def _stitch_static_tracks(self, tracks: List[_TrackRecord]) -> List[_TrackRecord]:
        """Join static pieces of one parked object that an occlusion longer than the track age
        split: no frame in common, anchors inside each other's static gate, same axis."""
        by_id = {t.track_id: t for t in tracks}
        for grp, params in STATIC_FIRST_PARAMS.items():
            while True:
                statics = [t for t in by_id.values() if t.cls_group == grp and t.mode == "static"]
                info = {
                    t.track_id: (t.anchor_xy(), t.axis(), {o.seq_pos for o in t.obs}) for t in statics
                }
                pairs = []
                for i, a in enumerate(statics):
                    anc_a, ax_a, sp_a = info[a.track_id]
                    for b in statics[i + 1 :]:
                        anc_b, ax_b, sp_b = info[b.track_id]
                        if sp_a & sp_b or _axis_angle_diff(ax_a, ax_b) > math.radians(30.0):
                            continue
                        heavier_a = sum(o.weight for o in a.obs) >= sum(o.weight for o in b.obs)
                        axis = ax_a if heavier_a else ax_b
                        r = self._gate_r(anc_b, anc_a, axis, params.static_along, params.static_across)
                        if r <= 1.0:
                            pairs.append((r, a.track_id, b.track_id))
                if not pairs:
                    break
                merged = set()
                for _r, ia, ib in sorted(pairs):
                    if ia in merged or ib in merged:
                        continue
                    keep, drop = sorted((by_id[ia], by_id[ib]), key=lambda t: t.obs[0].seq_pos)
                    keep.obs = sorted(keep.obs + drop.obs, key=lambda o: o.seq_pos)
                    del by_id[drop.track_id]
                    merged.update((ia, ib))
        return list(by_id.values())

    def _ask_expert(
        self,
        tr: _TrackRecord,
        cls_type: str,
        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]],
    ) -> Tuple[Optional[float], Optional["ExpertAnswer"], int]:
        """VLM heading (global frame), answer and seq_pos of the frame asked, for the track's best camera view.

        Nones (and seq_pos -1) when not asked.
        """
        from app.modules.lidar_3d.virtual_expert import MIN_SCORE_2D, VLM_CLASSES  # lazy: import cycle via qc_rules

        if self.expert is None or cls_type not in VLM_CLASSES:
            return None, None, -1
        seen = [
            o for o in tr.obs
            if o.cand.score2d >= MIN_SCORE_2D and o.cand.num_pts > 0
            and o.cand.camera in frame_records[o.seq_pos][1].cameras
        ]
        if not seen:
            return None, None, -1
        o = max(seen, key=lambda x: x.weight)
        calib = frame_records[o.seq_pos][1]
        ans, _why = self.expert.ask(calib.sample_token, calib.cameras[o.cand.camera], o.cand.box7, cls_type)
        if ans is None or ans.yaw_lidar is None:
            return None, ans, o.seq_pos
        T = np.asarray(calib.T_lidar_to_global, dtype=np.float64)
        return wrap_angle(ans.yaw_lidar + math.atan2(T[1, 0], T[0, 0])), ans, o.seq_pos

    def _refine_single_track(
        self,
        tr: _TrackRecord,
        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]],
        ask_vlm: bool = False,
    ) -> None:
        obs = tr.obs
        if not obs:
            return

        # T1: Weighted class consensus across observations
        cls_votes: Dict[str, float] = {}
        for o in obs:
            v = float(o.cand.fused_conf) * (1.0 + math.log1p(max(0, int(o.cand.num_pts))))
            cls_votes[o.cand.cls_type] = cls_votes.get(o.cand.cls_type, 0.0) + v
        consensus_cls = max(cls_votes.items(), key=lambda kv: kv[1])[0]
        tr.consensus_cls = consensus_cls
        tr.total_weight = float(sum(o.weight for o in obs))

        weights = [o.weight for o in obs]
        pos_arr = np.asarray([o.box7_g[:3] for o in obs], dtype=np.float64)
        lwh_arr = np.asarray([o.box7_g[3:6] for o in obs], dtype=np.float64)
        yaw_arr = np.asarray([o.box7_g[6] for o in obs], dtype=np.float64)

        heavy_vehicle_classes = ("truck", "bus", "trailer", "construction_vehicle")
        max_pts = max(int(o.cand.num_pts) for o in obs)
        if consensus_cls in heavy_vehicle_classes and len(obs) >= 2:
            size_weights = [
                float(o.weight)
                * (1.0 + math.log1p(max(0, int(o.cand.num_pts))))
                * (0.25 if (max_pts >= 200 and int(o.cand.num_pts) < 0.20 * max_pts) else 1.0)
                for o in obs
            ]
            lock_l = _weighted_quantile(lwh_arr[:, 0], size_weights, q=0.75)
            lock_w = _weighted_quantile(lwh_arr[:, 1], size_weights, q=0.50)
            lock_h = _weighted_quantile(lwh_arr[:, 2], size_weights, q=0.60)
        else:
            size_weights = weights
            lock_l = _weighted_median(lwh_arr[:, 0], weights)
            lock_w = _weighted_median(lwh_arr[:, 1], weights)
            lock_h = _weighted_median(lwh_arr[:, 2], weights)

        # Determine Stationary vs Dynamic (use dense frames for heavy vehicles so partial end-on frames don't fake motion)
        if consensus_cls in ("barrier", "traffic_cone") or len(obs) == 1:
            is_stationary = True
        else:
            motion_idx = list(range(len(obs)))
            if consensus_cls in heavy_vehicle_classes and len(obs) >= 4 and max_pts >= 200:
                dense_idx = [k for k, o in enumerate(obs) if int(o.cand.num_pts) >= 0.25 * max_pts]
                if len(dense_idx) >= 3:
                    motion_idx = dense_idx
            m_pos = pos_arr[motion_idx]
            net_disp = float(np.linalg.norm(m_pos[-1, :2] - m_pos[0, :2]))
            diffs_pair = np.linalg.norm(m_pos[:, None, :2] - m_pos[None, :, :2], axis=-1)
            max_span = float(np.max(diffs_pair))
            step_speeds = []
            for idx_m in range(1, len(motion_idx)):
                k_prev, k_curr = motion_idx[idx_m - 1], motion_idx[idx_m]
                dt_k = self._dt_seconds(
                    obs[k_prev].timestamp, obs[k_curr].timestamp, obs[k_prev].frame_idx, obs[k_curr].frame_idx
                )
                step_speeds.append(float(np.linalg.norm(pos_arr[k_curr, :2] - pos_arr[k_prev, :2])) / dt_k)
            med_speed = float(np.median(step_speeds)) if step_speeds else 0.0
            is_stationary = (
                net_disp < self.static_disp_thresh_m
                and max_span < self.static_disp_thresh_m * 1.45
                and med_speed < self.static_speed_thresh_mps
            )
            if tr.mode:
                # Static-first association: a track that stayed in its anchor gate for 4+ frames
                # is parked, whatever its raw detections' jitter. A shorter one may be a piece
                # of a mover, so it keeps the displacement test above.
                is_stationary = tr.mode == "static" and (len(obs) >= 4 or is_stationary)

        refined_boxes_g: List[np.ndarray] = []
        vlm_ans: Optional["ExpertAnswer"] = None
        vlm_sp = -1
        yaw_source = ""  # "" keeps each observation's own source
        vlm_conflict = False
        vlm_agrees = False  # a fast mover's velocity and the VLM point the same way
        if is_stationary:
            if len(obs) == 1:
                cx_g, cy_g, cz_g = pos_arr[0]
                yaw_g = axis_yaw = float(yaw_arr[0])
            else:
                if consensus_cls in heavy_vehicle_classes and max_pts >= 200:
                    pose_weights = np.asarray(size_weights, dtype=np.float64)
                elif consensus_cls in RIGID_VEHICLE_CLASSES and max_pts >= 200:
                    pose_weights = np.asarray(
                        [
                            float(o.weight)
                            * (1.0 + math.log1p(max(0, int(o.cand.num_pts))))
                            * (0.35 if int(o.cand.num_pts) < 0.20 * max_pts else 1.0)
                            for o in obs
                        ],
                        dtype=np.float64,
                    )
                else:
                    pose_weights = np.asarray(weights, dtype=np.float64)

                cx_g = _weighted_median(pos_arr[:, 0], pose_weights)
                cy_g = _weighted_median(pos_arr[:, 1], pose_weights)
                cz_g = _weighted_median(pos_arr[:, 2], pose_weights)
                # Double-angle circular consensus locks axis mod pi, rejecting 90-deg outlier flips
                c2 = float(np.sum(pose_weights * np.cos(2.0 * yaw_arr)))
                s2 = float(np.sum(pose_weights * np.sin(2.0 * yaw_arr)))
                axis_yaw = 0.5 * math.atan2(s2, c2) if (abs(c2) + abs(s2)) > 1e-8 else float(yaw_arr[0])
                sign_vote = float(
                    np.sum(
                        pose_weights
                        * np.where(np.cos(yaw_arr - axis_yaw) >= 0.0, 1.0, -1.0)
                    )
                )
                yaw_g = wrap_angle(axis_yaw if sign_vote >= 0.0 else axis_yaw + math.pi)
            # LiDAR keeps the axis; the VLM only picks which end is the front.
            vlm_yaw = None
            if ask_vlm:
                vlm_yaw, vlm_ans, vlm_sp = self._ask_expert(tr, consensus_cls, frame_records)
            if vlm_yaw is not None:
                if _axis_angle_diff(vlm_yaw, axis_yaw) <= VLM_AXIS_TOL_RAD:
                    yaw_g = wrap_angle(axis_yaw if math.cos(vlm_yaw - axis_yaw) >= 0.0 else axis_yaw + math.pi)
                    yaw_source = "vlm"
                else:
                    vlm_conflict = True
            for _o in obs:
                refined_boxes_g.append(
                    np.array([cx_g, cy_g, cz_g, lock_l, lock_w, lock_h, yaw_g], dtype=np.float64)
                )
        else:
            dt_list = [0.5]
            for k in range(1, len(obs)):
                dt_list.append(
                    self._dt_seconds(
                        obs[k - 1].timestamp,
                        obs[k].timestamp,
                        obs[k - 1].frame_idx,
                        obs[k].frame_idx,
                    )
                )
            pos_sm, vel_sm = rts_smooth(pos_arr[:, :2], dt_list)

            raw_yaws = yaw_arr.copy()
            max_rate_deg = (
                self.max_vehicle_yaw_rate_deg
                if consensus_cls in RIGID_VEHICLE_CLASSES + TWO_WHEELER_CLASSES
                else 60.0
            )
            # Align fast vehicles/bikes to smoothed global velocity & clamp slow frame jumps
            for k in range(len(obs)):
                spd = float(np.linalg.norm(vel_sm[k]))
                yk = float(raw_yaws[k])
                if spd >= 0.65 and consensus_cls in RIGID_VEHICLE_CLASSES + TWO_WHEELER_CLASSES:
                    v_yaw = math.atan2(float(vel_sm[k, 1]), float(vel_sm[k, 0]))
                    if math.cos(yk - v_yaw) < 0.0:
                        yk = wrap_angle(yk + math.pi)
                    diff = wrap_angle(yk - v_yaw)
                    lim = math.radians(18.0)
                    yk = wrap_angle(v_yaw + float(np.clip(diff, -lim, lim)))
                elif k > 0:
                    prev_y = float(raw_yaws[k - 1])
                    if math.cos(yk - prev_y) < 0.0:
                        yk = wrap_angle(yk + math.pi)
                    max_step = math.radians(max_rate_deg * dt_list[k])
                    diff = wrap_angle(yk - prev_y)
                    yk = wrap_angle(prev_y + float(np.clip(diff, -max_step, max_step)))
                raw_yaws[k] = yk

            # Velocity decides the heading of a mover; the VLM only for a slow one, or as a check (sizes mode).
            is_fast = consensus_cls in RIGID_VEHICLE_CLASSES + TWO_WHEELER_CLASSES and bool(
                np.any(np.linalg.norm(vel_sm, axis=1) >= MOVING_SPEED_MPS)
            )
            if ask_vlm and (self.vlm_mode == "direction_size" or not is_fast):
                vlm_yaw, vlm_ans, vlm_sp = self._ask_expert(tr, consensus_cls, frame_records)
                if vlm_yaw is not None:
                    mean_yaw = math.atan2(float(np.mean(np.sin(raw_yaws))), float(np.mean(np.cos(raw_yaws))))
                    if _axis_angle_diff(vlm_yaw, mean_yaw) > VLM_AXIS_TOL_RAD:
                        vlm_conflict = True
                    elif is_fast:
                        vlm_conflict = math.cos(mean_yaw - vlm_yaw) < 0.0
                        vlm_agrees = not vlm_conflict
                    else:
                        if math.cos(mean_yaw - vlm_yaw) < 0.0:
                            raw_yaws = np.asarray([wrap_angle(float(y) + math.pi) for y in raw_yaws])
                        yaw_source = "vlm"

            # Mild temporal circular smoothing across neighbors
            sm_yaws = raw_yaws.copy()
            for k in range(len(obs)):
                lo = max(0, k - 1)
                hi = min(len(obs), k + 2)
                ys = raw_yaws[lo:hi]
                sm_yaws[k] = wrap_angle(float(math.atan2(np.mean(np.sin(ys)), np.mean(np.cos(ys)))))

            for k, o in enumerate(obs):
                cz_k = 0.6 * float(o.box7_g[2]) + 0.4 * _weighted_median(pos_arr[:, 2], weights)
                refined_boxes_g.append(
                    np.array(
                        [pos_sm[k, 0], pos_sm[k, 1], cz_k, lock_l, lock_w, lock_h, sm_yaws[k]],
                        dtype=np.float64,
                    )
                )

        # The view names the hidden side only when the VLM heading matches the box axis.
        if (self.vlm_mode == "direction_size" and vlm_ans is not None and vlm_ans.lwh is not None
                and (yaw_source == "vlm" or vlm_agrees)):
            lock_l, lock_w = vlm_hidden_size(consensus_cls, vlm_ans.view, (lock_l, lock_w), vlm_ans.lwh)
            # One sensor position (the frame asked) for the whole track: per frame, the grown side would flip
            # once the ego passes the object and the box would jump.
            sensor_xy = _sensor_xy(frame_records[vlm_sp][1])
            refined_boxes_g = [grow_away_from_sensor(b_g, (lock_l, lock_w), sensor_xy) for b_g in refined_boxes_g]

        for o, b_g in zip(obs, refined_boxes_g):
            cand_updated = FrameCandidate3D(
                cls_type=consensus_cls,
                box7=o.cand.box7,
                score2d=o.cand.score2d,
                fused_conf=o.cand.fused_conf,
                reproj_iou=o.cand.reproj_iou,
                num_pts=o.cand.num_pts,
                valid_kpts=o.cand.valid_kpts,
                yaw_source=yaw_source or o.cand.yaw_source,
                flag_color="YELLOW" if vlm_conflict and o.cand.flag_color == "GREEN" else o.cand.flag_color,
                branch_attr="B_pose_guided" if consensus_cls in VRU_BRANCH_CLASSES else "A_vehicle_lshape",
                camera=o.cand.camera,
                is_monocular=o.cand.is_monocular,
                vlm_view=vlm_ans.view if vlm_ans is not None else "",
            )
            tr.refined_by_seqpos[o.seq_pos] = (b_g, cand_updated, False)

        # T3: Short-gap occlusion interpolation between consecutive hits
        if len(obs) >= 2 and self.gap_fill_max_frames > 0:
            for k in range(len(obs) - 1):
                sp0, sp1 = obs[k].seq_pos, obs[k + 1].seq_pos
                gap = sp1 - sp0 - 1
                if 1 <= gap <= self.gap_fill_max_frames:
                    b0 = refined_boxes_g[k]
                    b1 = refined_boxes_g[k + 1]
                    interp_conf = round(
                        0.85 * min(float(obs[k].cand.fused_conf), float(obs[k + 1].cand.fused_conf)),
                        4,
                    )
                    for sp in range(sp0 + 1, sp1):
                        alpha = float(sp - sp0) / float(sp1 - sp0)
                        c_xyz = (1.0 - alpha) * b0[:3] + alpha * b1[:3]
                        y_mid = _interp_angle(float(b0[6]), float(b1[6]), alpha)
                        b_mid = np.array(
                            [c_xyz[0], c_xyz[1], c_xyz[2], lock_l, lock_w, lock_h, y_mid],
                            dtype=np.float64,
                        )
                        interp_cand = FrameCandidate3D(
                            cls_type=consensus_cls,
                            box7=b_mid,
                            score2d=interp_conf,
                            fused_conf=interp_conf,
                            reproj_iou=min(obs[k].cand.reproj_iou, obs[k + 1].cand.reproj_iou),
                            num_pts=0,
                            valid_kpts=0,
                            yaw_source="track_interp",
                            flag_color="YELLOW",
                            branch_attr=(
                                "B_pose_guided" if consensus_cls in VRU_BRANCH_CLASSES else "A_vehicle_lshape"
                            ),
                            camera=obs[k].cand.camera,
                            is_monocular=False,
                            vlm_view=vlm_ans.view if vlm_ans is not None else "",
                        )
                        tr.refined_by_seqpos[sp] = (b_mid, interp_cand, True)

    def refine_sequence(
        self,
        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]],
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[int, List[CuboidPrediction3D]]:
        """Refine all frames of a scene jointly: tracking, RTS, yaw lock, gap fill, and strict NMS.

        ``should_cancel`` is checked before each track, because a track may ask the VLM (seconds, paid).
        """
        if not frame_records:
            return {}
        if self.expert is not None:
            for fidx, calib, _cands in frame_records:
                if calib.T_lidar_to_global is None:
                    raise ConfigurationError(
                        f"Frame {fidx} (sample {calib.sample_token}): no LiDAR pose for the VLM heading"
                    )

        tracks = self._associate_sequence(frame_records)
        if self.static_first:
            tracks = self._stitch_static_tracks(tracks)
        for tr in tracks:
            self._refine_single_track(tr, frame_records)

        # T4a: Deduplicate tracks overlapping on >= 50% of co-visible frames
        tracks.sort(key=lambda t: (len(t.obs) >= 2, t.total_weight), reverse=True)
        kept_tracks: List[_TrackRecord] = []
        for tr in tracks:
            tr_sps = set(tr.refined_by_seqpos.keys())
            if not tr_sps:
                continue
            dup = False
            for ktr in kept_tracks:
                if tr.cls_group != ktr.cls_group:
                    continue
                common = sorted(tr_sps & set(ktr.refined_by_seqpos.keys()))
                if not common:
                    continue
                ov_count = 0
                dist_thr = 1.3 if tr.cls_group == "vehicle" else 0.55
                for sp in common:
                    b_tr = tr.refined_by_seqpos[sp][0]
                    b_kt = ktr.refined_by_seqpos[sp][0]
                    _iou, ios = bev_oriented_overlap(b_tr, b_kt)
                    if ios >= 0.30 or float(np.linalg.norm(b_tr[:2] - b_kt[:2])) <= dist_thr:
                        ov_count += 1
                if ov_count >= max(1, math.ceil(0.5 * len(common))):
                    dup = True
                    break
            if not dup:
                kept_tracks.append(tr)

        # Drop weak interior 1-frame flickers
        n_frames = len(frame_records)
        kept_tracks = [
            tr for tr in kept_tracks
            if not (
                len(tr.obs) == 1
                and 0 < tr.obs[0].seq_pos < n_frames - 1
                and (tr.obs[0].cand.is_monocular or float(tr.obs[0].cand.fused_conf) < self.single_frame_min_conf)
            )
        ]

        # Refine again with the VLM, only for the tracks that are left: each question costs money.
        if self.expert is not None:
            for tr in kept_tracks:
                if should_cancel is not None and should_cancel():
                    raise CancelledError("3D tracking cancelled by user.")
                self._refine_single_track(tr, frame_records, ask_vlm=True)

        # T4b: Build per-frame candidate pools
        per_frame_items: Dict[int, List[Tuple[FrameCandidate3D, int, bool]]] = {
            seq_pos: [] for seq_pos in range(n_frames)
        }
        for tr in kept_tracks:
            hits = len(tr.obs)
            for sp, (b_g, base_cand, is_occluded_interp) in tr.refined_by_seqpos.items():
                calib = frame_records[sp][1]
                T_l2g = (
                    np.asarray(calib.T_lidar_to_global, dtype=np.float64)
                    if calib.T_lidar_to_global is not None
                    else np.eye(4, dtype=np.float64)
                )
                b_l = box_global_to_lidar(b_g, np.linalg.inv(T_l2g))
                max_r = CLASS_RANGE_LIMIT_M.get(base_cand.cls_type, 50.0)
                if math.hypot(float(b_l[0]), float(b_l[1])) > max_r:
                    continue
                cand_frame = FrameCandidate3D(
                    cls_type=base_cand.cls_type,
                    box7=b_l,
                    score2d=base_cand.score2d,
                    fused_conf=base_cand.fused_conf,
                    reproj_iou=base_cand.reproj_iou,
                    num_pts=base_cand.num_pts,
                    valid_kpts=base_cand.valid_kpts,
                    yaw_source=base_cand.yaw_source,
                    flag_color=base_cand.flag_color,
                    branch_attr=base_cand.branch_attr,
                    camera=base_cand.camera,
                    is_monocular=base_cand.is_monocular,
                    vlm_view=base_cand.vlm_view,
                )
                per_frame_items[sp].append((cand_frame, tr.track_id, is_occluded_interp, hits))

        # T4c: Final per-frame strict non-overlap NMS and conversion to CuboidPrediction3D
        out_by_frame: Dict[int, List[CuboidPrediction3D]] = {}
        for seq_pos, (fidx, _calib, _orig_cands) in enumerate(frame_records):
            items = per_frame_items.get(seq_pos, [])
            cands_sp = [it[0] for it in items]
            hits_sp = [it[3] for it in items]
            kept_cands, kept_idxs = apply_strict_non_overlap_nms(
                cands_sp, config=self.config, track_hits=hits_sp
            )

            preds_sp: List[CuboidPrediction3D] = []
            for cand, orig_i in zip(kept_cands, kept_idxs):
                tid = int(items[orig_i][1])
                flag_cvat = {"GREEN": "OK", "YELLOW": "REVIEW", "RED": "POOR"}.get(
                    cand.flag_color, "REVIEW"
                )
                box_list = [float(v) for v in cand.box7[:7]]
                preds_sp.append(
                    CuboidPrediction3D(
                        cls_type=cand.cls_type,
                        cuboid_points=box7_to_cvat_cuboid16(box_list),
                        heading_points=(
                            box7_to_heading_cuboid16(box_list)
                            if self.include_heading_pointer
                            else None
                        ),
                        confidence=round(float(cand.fused_conf), 4),
                        track_id=tid,
                        # Gap-filled boxes are marked via lqs_flag=REVIEW (flag_color YELLOW);
                        # `occluded` stays the annotator's visibility call per guideline.
                        occluded=False,
                        attributes={
                            "lqs_flag": flag_cvat,
                            "lqs_score": f"{float(cand.fused_conf):.2f}",
                            "branch": cand.branch_attr,
                            "camera": cand.camera,
                            # Only with the VLM on: tasks made before it have no such attributes.
                            **(
                                {"yaw_source": cand.yaw_source, "vlm_view": cand.vlm_view}
                                if self.vlm_mode != "off"
                                else {}
                            ),
                        },
                        num_pts=int(cand.num_pts),
                        fit_quality=(
                            float(np.clip(cand.reproj_iou, 0.0, 1.0))
                            if int(cand.num_pts) > 0
                            else 0.0
                        ),
                    )
                )
            out_by_frame[fidx] = preds_sp

        return out_by_frame
