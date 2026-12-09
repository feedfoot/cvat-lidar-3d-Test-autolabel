"""AutoExpert auto3D as the 3D pre-label engine (nuScenes, LIDAR_TOP + 6 cameras).

The work runs in the AutoExpert GPU worker (``cvat_3d/worker.py`` of the AutoExpert repo): ft-GroundingDINO on
the 18 guideline classes, SAM masks, v-MHT cuboids with sweep aggregation and geometric scores, then
tracking-based score refinement, over every scene that holds the task's frames. This adapter sends the frames'
nuScenes sample tokens, waits for the run, and turns the global-frame boxes into LIDAR_TOP cuboids.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.backends.local_models import LocalModelManager
from app.core.enums import AnnotationMethod, BackendType, DataType, ShapeType
from app.core.exceptions import CancelledError, ConfigurationError, InferenceError
from app.core.ir import CanonicalShape, IRRecord
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.base_adapter import AdapterCapability, ModuleAdapter, ParameterSpec, PreflightReport
from app.modules.lidar_3d.nuscenes_dataset import global_box_to_lidar
from app.modules.lidar_3d.nuscenes_profile import (
    NuScenesFrameCalib,
    load_nuscenes_sidecar,
    parse_nuscenes_pcd_header,
)
from app.modules.lidar_3d.tools.boxes import box9_to_points

logger = logging.getLogger(__name__)

WORKER_URL = os.environ.get("AUTOEXPERT_WORKER_URL", "http://autoexpert_worker:8770")
POLL_S = 5.0
RUN_TIMEOUT_S = float(os.environ.get("AUTOEXPERT_RUN_TIMEOUT_S", 6 * 3600))  # one scene ~1.5 h on a 4 GB GPU

# The 18 classes of the AutoExpert-nuScenes guideline, as the worker names them.
AUTOEXPERT_CLASSES = [
    "car", "truck", "trailer", "bus", "construction_vehicle", "bicycle", "motorcycle", "emergency_vehicle",
    "adult", "child", "police_officer", "construction_worker", "stroller", "personal_mobility",
    "pushable_pullable", "debris", "traffic_cone", "barrier",
]
# A task labelled with the 10 nuScenes detection classes gets the guideline class's parent.
_TEN_CLASS_PARENT = {
    "adult": "pedestrian", "child": "pedestrian", "police_officer": "pedestrian",
    "construction_worker": "pedestrian", "emergency_vehicle": "car",
}


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def label_map(labels: List[CVATLabelInfo]) -> Dict[str, str]:
    """AutoExpert class -> task label name, for the classes the task can hold.

    A label matches by its name or, for dotted nuScenes names (``human.pedestrian.adult``), its last part.
    """
    by_key: Dict[str, str] = {}
    for lbl in labels:
        by_key.setdefault(_norm(lbl.name), lbl.name)
        last = _norm(lbl.name.split(".")[-1])
        by_key.setdefault({"trafficcone": "traffic_cone", "construction": "construction_vehicle"}.get(last, last),
                          lbl.name)
    out: Dict[str, str] = {}
    for cls in AUTOEXPERT_CLASSES:
        target = by_key.get(cls) or by_key.get(_TEN_CLASS_PARENT.get(cls, ""))
        if target:
            out[cls] = target
    return out


def frame_calib(project_root: Path, fpath: Path, raw_name: str) -> NuScenesFrameCalib:
    """The frame's nuScenes token and pose, from the .pcd header or the calibration sidecar."""
    try:
        calib = parse_nuscenes_pcd_header(fpath.read_bytes()[:16384])
    except OSError:
        calib = None
    if calib is None or not calib.sample_token or calib.T_lidar_to_global is None:
        stem = Path(raw_name).name.split(".")[0]
        side = load_nuscenes_sidecar(project_root, stem)
        if side is not None:
            calib = side if calib is None else calib
            calib.sample_token = calib.sample_token or side.sample_token
            if calib.T_lidar_to_global is None:
                calib.T_lidar_to_global = side.T_lidar_to_global
    if calib is None or calib.sample_token in ("", "unknown") or calib.T_lidar_to_global is None:
        raise ConfigurationError(
            f"Frame {raw_name} has no nuScenes sample token and pose (# NUSCENES_* .pcd header or sidecar); "
            "AutoExpert reads the scene from nuScenes."
        )
    return calib


def boxes_to_shapes(
    frame_idx: int,
    boxes: List[Dict[str, Any]],
    T_lidar_to_global: np.ndarray,
    labels: Dict[str, str],
    min_score: float,
    module_id: str,
) -> List[IRRecord]:
    T_global_to_lidar = np.linalg.inv(np.asarray(T_lidar_to_global, dtype=np.float64).reshape(4, 4))
    out: List[IRRecord] = []
    for box in boxes:
        score = float(box["detection_score"])
        label = labels.get(box["detection_name"])
        if label is None or score < min_score:
            continue
        x, y, z, l, w, h, yaw = global_box_to_lidar(T_global_to_lidar, box["translation"], box["rotation"],
                                                    box["size"])
        out.append(CanonicalShape(
            frame=frame_idx, label=label, shape_type=ShapeType.CUBOID,
            points=box9_to_points([x, y, z, l, w, h, yaw, 0.0, 0.0]),
            confidence=min(max(score, 0.0), 1.0),
            attributes={"autoexpert_class": box["detection_name"]},
            source_module=module_id,
        ))
    return out


def _call(method: str, path: str, body: Optional[dict] = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(WORKER_URL + path, data, {"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        raise InferenceError(f"AutoExpert worker {method} {path}: HTTP {e.code} {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise ConfigurationError(f"AutoExpert worker at {WORKER_URL} is not reachable: {e}") from e


class AutoExpertAdapter(ModuleAdapter):
    module_id = "autoexpert_3d"
    display_name = "AutoExpert auto3D (18 guideline classes)"
    method = AnnotationMethod.DETECTION_3D
    supported_data_types = [DataType.POINTCLOUD_3D]
    supported_backends = [BackendType.LOCAL]
    output_shape_types = [ShapeType.CUBOID]
    uses_sequential_pipeline = True

    PARAMETERS = [
        ParameterSpec(
            name="min_score", label="Minimum score", type="float", default=0.3, min=0.0, max=1.0, step=0.05,
            description="Cuboids scored below this (after tracking refinement) are not written.",
            when_to_use="0.3 keeps about as many cars as the nuScenes GT on scene-0916; lower it to review more.",
        ),
    ]

    def describe_capability(
        self, task_meta: Optional[TaskMetadata], local_models: LocalModelManager
    ) -> AdapterCapability:
        try:
            _call("GET", "/health", timeout=5.0)
            enabled, reason = True, ""
        except (ConfigurationError, InferenceError) as e:
            enabled, reason = False, str(e)
        return AdapterCapability(
            module_id=self.module_id, display_name=self.display_name,
            description="AutoExpert (NeurIPS 2026): ft-GroundingDINO + SAM + v-MHT + tracking scores, "
                        "18 classes from the nuScenes annotation guideline.",
            when_to_use="nuScenes tasks whose frames carry sample tokens.",
            method=self.method, supported_data_types=self.supported_data_types,
            supported_backends=self.supported_backends, output_shape_types=self.output_shape_types,
            parameters=self.PARAMETERS, uses_sequential_pipeline=True, enabled=enabled, disabled_reason=reason,
        )

    def preflight_check(
        self, task_meta: TaskMetadata, params: Dict[str, Any], backend_type: BackendType,
        local_models: LocalModelManager,
    ) -> PreflightReport:
        mapping = label_map(task_meta.labels)
        unmatched = [c for c in AUTOEXPERT_CLASSES if c not in mapping]
        return PreflightReport(
            compatible=bool(mapping),
            matched_labels=sorted(set(mapping.values())),
            unmatched_model_classes=unmatched,
            warnings=[f"{len(unmatched)} AutoExpert classes have no task label and are dropped."] if unmatched else [],
            summary=f"{len(mapping)} of 18 AutoExpert classes map to task labels.",
        )

    def predict_frame(self, frame_idx, image_path, task_meta, params, backend_type, local_models):
        return self.predict_sequence([(frame_idx, image_path)], task_meta, params, backend_type, local_models)

    def predict_sequence(
        self,
        frames: List[Tuple[int, Path]],
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
        *,
        on_frame_complete: Optional[Callable[[int, List[IRRecord]], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[IRRecord]:
        labels = label_map(task_meta.labels)
        if not labels:
            raise ConfigurationError("The task has none of the 18 AutoExpert labels (or their nuScenes parents).")
        min_score = float(params.get("min_score", 0.3))
        project_root = local_models.settings.project_root
        calibs = {
            fidx: frame_calib(project_root, fpath, task_meta.frame_names.get(fidx, fpath.name))
            for fidx, fpath in frames
        }
        results = self._run_worker([c.sample_token for c in calibs.values()], should_cancel)

        records: List[IRRecord] = []
        for fidx, calib in sorted(calibs.items()):
            recs = boxes_to_shapes(fidx, results[calib.sample_token], calib.T_lidar_to_global, labels,
                                   min_score, self.module_id)
            records.extend(recs)
            if on_frame_complete:
                on_frame_complete(fidx, recs)
        return records

    def _run_worker(self, tokens: List[str], should_cancel: Optional[Callable[[], bool]]) -> Dict[str, list]:
        run_id = _call("POST", "/runs", {"sample_tokens": tokens})["run_id"]
        deadline = time.monotonic() + RUN_TIMEOUT_S
        while True:
            if should_cancel and should_cancel():
                _call("POST", f"/runs/{run_id}/cancel")
                raise CancelledError("AutoExpert run stopped by user.")
            status = _call("GET", f"/runs/{run_id}")
            if status["state"] == "done":
                missing = [t for t in tokens if t not in status["results"]]
                if missing:
                    raise InferenceError(f"AutoExpert worker returned no answer for {len(missing)} frames.")
                return status["results"]
            if status["state"] in ("failed", "cancelled"):
                raise InferenceError(f"AutoExpert run {run_id} {status['state']}: {status['error']}")
            if time.monotonic() > deadline:
                _call("POST", f"/runs/{run_id}/cancel")
                raise InferenceError(f"AutoExpert run {run_id} took more than {RUN_TIMEOUT_S:.0f} s.")
            logger.info("AutoExpert run %s: stage %s/%s %s", run_id, status["stage_index"], status["stage_count"],
                        status["stage"])
            time.sleep(POLL_S)
