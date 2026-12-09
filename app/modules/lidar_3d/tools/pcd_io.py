"""Read .pcd files (ASCII or binary) as sent by CVAT, with their # NUSCENES_* calibration header."""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import numpy as np


def parse_pcd_bytes(
    pcd_bytes: bytes,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Parse ASCII or binary PCL ``.pcd`` bytes into ``(N, 4)`` float32 points + optional calib dict."""
    marker_bin = b"DATA binary\n"
    marker_bin_crlf = b"DATA binary\r\n"
    marker_ascii = b"DATA ascii\n"
    marker_ascii_crlf = b"DATA ascii\r\n"

    is_binary = True
    data_offset = -1
    for marker, binary_flag in (
        (marker_bin, True),
        (marker_bin_crlf, True),
        (marker_ascii, False),
        (marker_ascii_crlf, False),
    ):
        idx = pcd_bytes.find(marker)
        if idx >= 0:
            data_offset = idx + len(marker)
            is_binary = binary_flag
            break

    if data_offset < 0:
        raise ValueError("Unsupported or malformed .pcd file (missing DATA binary/ascii header).")

    header_text = pcd_bytes[:data_offset].decode("utf-8", errors="ignore")
    calib_dict: Dict[str, np.ndarray] = {}
    fields: List[str] = ["x", "y", "z", "intensity"]
    sizes: List[int] = []
    types: List[str] = []

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if line.startswith("# CALIB_P2:"):
            calib_dict["P2"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.startswith("# CALIB_R0_rect:"):
            calib_dict["R0_rect"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.startswith("# CALIB_Tr_velo_to_cam:"):
            calib_dict["Tr_velo_to_cam"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.upper().startswith("FIELDS "):
            fields = line.split()[1:]
        elif line.upper().startswith("SIZE "):
            sizes = [int(x) for x in line.split()[1:]]
        elif line.upper().startswith("TYPE "):
            types = line.split()[1:]

    n_fields = max(3, len(fields))
    payload = pcd_bytes[data_offset:]

    if is_binary:
        all_f32 = (
            (not sizes or all(s == 4 for s in sizes[:n_fields]))
            and (not types or all(t.upper() == "F" for t in types[:n_fields]))
        )
        if all_f32:
            raw_floats = np.frombuffer(payload, dtype=np.float32)
            n_pts = len(raw_floats) // n_fields
            pts = raw_floats[: n_pts * n_fields].reshape(n_pts, n_fields).copy()
        else:
            # Structured dtype for mixed PCD field widths (e.g., x/y/z float32 + rgb uint32)
            dtype_fields = []
            for idx_f, fname in enumerate(fields):
                sz = sizes[idx_f] if idx_f < len(sizes) else 4
                tp = types[idx_f].upper() if idx_f < len(types) else "F"
                kind = {"F": "f", "I": "i", "U": "u"}.get(tp, "f")
                dtype_fields.append((fname, f"<{kind}{sz}"))
            dt = np.dtype(dtype_fields)
            n_pts = len(payload) // dt.itemsize
            arr = np.frombuffer(payload[: n_pts * dt.itemsize], dtype=dt)
            x = arr[fields[0]].astype(np.float32)
            y = arr[fields[1]].astype(np.float32)
            z = arr[fields[2]].astype(np.float32)
            inten = (
                arr[fields[3]].astype(np.float32)
                if len(fields) >= 4
                else np.ones_like(x, dtype=np.float32)
            )
            pts = np.column_stack((x, y, z, inten))
    else:
        text = payload.decode("utf-8", errors="ignore").strip()
        if not text:
            pts = np.empty((0, 4), dtype=np.float32)
        else:
            pts = np.loadtxt(io.StringIO(text), dtype=np.float32)
            if pts.ndim == 1:
                pts = pts.reshape(1, -1)

    if pts.size == 0:
        return np.empty((0, 4), dtype=np.float32), (calib_dict if len(calib_dict) == 3 else None)

    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    elif pts.shape[1] > 4:
        pts = pts[:, :4]

    finite_mask = np.all(np.isfinite(pts[:, :3]), axis=1)
    pts = pts[finite_mask]
    calib_out = calib_dict if {"P2", "R0_rect", "Tr_velo_to_cam"}.issubset(calib_dict) else None
    return np.ascontiguousarray(pts, dtype=np.float32), calib_out
