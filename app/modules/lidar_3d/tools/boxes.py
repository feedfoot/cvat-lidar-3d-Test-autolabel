"""CVAT 3D cuboids <-> box9, and point tests against boxes.

CVAT stores a cuboid as ``points = [cx, cy, cz, rx, ry, rz, sx, sy, sz, 0, 0, 0, 0, 0, 0, 0]``: the centre,
three Euler angles and the full size along the box's own x, y and z axes. The 3D canvas applies the angles
in three.js order ``'XYZ'``, so a box's rotation is ``R = Rx(rx) @ Ry(ry) @ Rz(rz)`` and a point of the box
frame maps to the LiDAR frame as ``p = R @ q + c``.

A box9 is ``(cx, cy, cz, l, w, h, yaw, pitch, roll)`` with ``yaw = rz``, ``pitch = ry`` and ``roll = rx``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

CVAT_POINTS_LEN = 16
BOX9_FIELDS = ("cx", "cy", "cz", "l", "w", "h", "yaw", "pitch", "roll")

Box7 = Tuple[float, float, float, float, float, float, float]  # cx, cy, cz, l, w, h, yaw


def points_to_box9(points: Sequence[float]) -> np.ndarray:
    """CVAT cuboid ``points`` to a box9 array. Sizes are taken as absolute values."""
    if len(points) < 9:
        raise ValueError(f"A CVAT cuboid has at least 9 values, got {len(points)}.")
    p = np.asarray([float(v) for v in points[:9]], dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("Cuboid points must be finite numbers.")
    return np.array([p[0], p[1], p[2], abs(p[6]), abs(p[7]), abs(p[8]), p[5], p[4], p[3]], dtype=np.float64)


def box9_to_points(box9: Sequence[float], template: Optional[Sequence[float]] = None) -> List[float]:
    """A box9 back to CVAT cuboid ``points`` (16 values). Values past the 9th come from ``template``."""
    b = [float(v) for v in box9]
    out = [b[0], b[1], b[2], b[8], b[7], b[6], b[3], b[4], b[5]]
    tail = [float(v) for v in (template or [])[9:CVAT_POINTS_LEN]]
    out.extend(tail)
    out.extend([0.0] * (CVAT_POINTS_LEN - len(out)))
    return out


def box9_to_box7(box9: Sequence[float]) -> Box7:
    """Drop pitch and roll: the box7 the auto label pipeline and QC use."""
    b = [float(v) for v in box9]
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6])


def rotation_matrix(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Box frame -> LiDAR frame rotation, ``Rx(roll) @ Ry(pitch) @ Rz(yaw)`` (three.js 'XYZ')."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rx @ ry @ rz


def box_rotation(box9: Sequence[float]) -> np.ndarray:
    return rotation_matrix(float(box9[6]), float(box9[7]), float(box9[8]))


def to_box_frame(points_xyz: np.ndarray, box9: Sequence[float]) -> np.ndarray:
    """Points ``(N, 3)`` in the LiDAR frame -> coordinates in the box frame (centre at 0, x along l)."""
    pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
    centre = np.asarray(box9[:3], dtype=np.float64)
    # p = R q + c  =>  q = R^T (p - c); for row vectors that is (p - c) @ R.
    return (pts - centre) @ box_rotation(box9)


def points_in_box(points_xyz: np.ndarray, box9: Sequence[float], margin: float = 0.0) -> np.ndarray:
    """Boolean mask of the points inside the box, grown by ``margin`` metres on every side."""
    if len(points_xyz) == 0:
        return np.zeros(0, dtype=bool)
    local = to_box_frame(points_xyz, box9)
    half = np.asarray(box9[3:6], dtype=np.float64) / 2.0 + float(margin)
    return np.all(np.abs(local) <= half, axis=1)


def bottom_centre(box9: Sequence[float]) -> np.ndarray:
    """Centre of the box's bottom face in the LiDAR frame (follows pitch and roll)."""
    centre = np.asarray(box9[:3], dtype=np.float64)
    return centre - box_rotation(box9) @ np.array([0.0, 0.0, float(box9[5]) / 2.0])
