"""AutoExpert authors' 3D results (nuScenes submission JSON) as evaluation predictions in LIDAR_TOP.

The file is in the global frame with nuScenes sizes [w, l, h], 18 LT3D classes, no track ids. Boxes go through
the same conversion as the GT (`global_box_to_lidar`), so both sides of the evaluation share one code path.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from app.modules.lidar_3d.nuscenes_dataset import global_box_to_lidar
from app.modules.lidar_3d.nuscenes_profile import LT3D_CLASSES

# Best F1@2m on val4 (18 classes 0.577, folded to 10 classes 0.621), swept 0.06-0.50 on 05/12/2026.
# Fixed from here on: the file has ~209 boxes per sample, most of them low-score duplicates.
AUTHOR_SCORE_THRESHOLD = 0.26


class _HasLidarPose(Protocol):
    def global_to_lidar(self, sample_token: str) -> np.ndarray: ...


def author_preds(
    ds: _HasLidarPose,
    results: Dict[str, List[Dict[str, Any]]],
    score_threshold: float,
    category_map: Optional[Dict[str, str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Predictions by sample token. ``category_map`` folds LT3D classes (e.g. ``LT3D_TO_DET``); unmapped boxes drop."""
    if not 0.0 <= score_threshold <= 1.0:
        raise ValueError(f"score_threshold must be in [0, 1], got {score_threshold}")
    preds: Dict[str, List[Dict[str, Any]]] = {}
    for token, boxes in results.items():
        T = ds.global_to_lidar(token)
        frame: List[Dict[str, Any]] = []
        for b in boxes:
            name = b["detection_name"]
            if name not in LT3D_CLASSES:
                raise ValueError(f"Sample {token}: unknown class {name!r} in the authors' results")
            if (
                not math.isfinite(b["detection_score"])
                or np.linalg.norm(b["rotation"]) < 1e-6
                or not np.all(np.isfinite(b["translation"]))
                or not np.all(np.asarray(b["size"], dtype=float) > 0)
            ):
                raise ValueError(f"Sample {token}: bad score, rotation, translation or size in the authors' results: {b}")
            cls = name if category_map is None else category_map.get(name)
            if cls is None or b["detection_score"] < score_threshold:
                continue
            frame.append({
                "category": cls,
                "box": global_box_to_lidar(T, b["translation"], b["rotation"], b["size"]),
                "confidence": float(b["detection_score"]),
            })
        preds[token] = frame
    return preds
