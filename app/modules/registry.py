"""Capability-based registry exposing only genuinely implemented & task-compatible workflows."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.backends.local_models import LocalModelManager
from app.core.enums import (
    AnnotationMethod,
    BackendType,
    DataType,
    SceneBranch,
    SceneDomain,
)
from app.cvat.task_service import TaskMetadata
from app.modules.base_adapter import AdapterCapability, ModuleAdapter

_METHOD_LABELS: Dict[AnnotationMethod, str] = {
    AnnotationMethod.DETECTION_3D: "3D Object Detection / Cuboids (AutoExpert / LiDAR + cameras)",
    AnnotationMethod.SEGMENTATION_3D: "3D Point Cloud Segmentation (LiDAR)",
}

SCENE_TAXONOMY: List[Dict[str, Any]] = [
    {
        "id": SceneDomain.EXTERIOR.value,
        "label": "Ngoài xe (Exterior 3D)",
        "description": "Gán nhãn 3D Point Cloud / LiDAR ngoài xe.",
        "branches": [
            {
                "id": SceneBranch.EXTERIOR_3D.value,
                "label": "3D (LiDAR / Point Cloud)",
                "description": "Phát hiện 3D Cuboid trên dữ liệu nuScenes đầy đủ (LIDAR_TOP + 6 camera, có calib): LiDAR-First, frustum từ camera.",
                "allowed_methods": [
                    AnnotationMethod.DETECTION_3D.value,
                    AnnotationMethod.SEGMENTATION_3D.value,
                ],
                "recommended_methods": [
                    AnnotationMethod.DETECTION_3D.value,
                ],
                "default_data_types": [DataType.POINTCLOUD_3D.value],
            },
        ],
    },
]


def _branches_for_method(method_value: str) -> List[str]:
    branches: List[str] = []
    for dom in SCENE_TAXONOMY:
        for br in dom["branches"]:
            if method_value in br["allowed_methods"]:
                branches.append(br["id"])
    return branches


def _recommend_scene_branch(
    task_meta: Optional[TaskMetadata],
    eff_type: DataType,
) -> tuple[str, str]:
    del task_meta, eff_type
    return SceneDomain.EXTERIOR.value, SceneBranch.EXTERIOR_3D.value


class CapabilityRegistry:
    """Evaluates DataType x AnnotationMethod x Backend compatibility for any CVAT task."""

    def __init__(self, adapters: Optional[List[ModuleAdapter]] = None) -> None:
        self._adapters: Dict[str, ModuleAdapter] = {}
        for adapter in adapters or []:
            self.register(adapter)

    def register(self, adapter: ModuleAdapter) -> None:
        self._adapters[adapter.module_id] = adapter

    def get_adapter(self, module_id: str) -> Optional[ModuleAdapter]:
        return self._adapters.get(module_id)

    def list_adapters(self) -> List[ModuleAdapter]:
        return list(self._adapters.values())

    def build_matrix(
        self,
        task_meta: Optional[TaskMetadata],
        local_models: LocalModelManager,
        *,
        selected_data_type: Optional[DataType] = None,
    ) -> Dict[str, Any]:
        """Compute full UI capability matrix for the current task (or offline catalog view)."""
        eff_type = selected_data_type or (task_meta.data_type if task_meta else DataType.POINTCLOUD_3D)
        models_by_id = {m["id"]: m for m in local_models.list_models()}

        options: List[Dict[str, Any]] = []
        covered_methods: set[AnnotationMethod] = set()

        for adapter in self._adapters.values():
            cap = adapter.describe_capability(task_meta, local_models)
            covered_methods.add(cap.method)

            type_ok = eff_type in cap.supported_data_types
            for backend in (BackendType.LOCAL,):
                backend_supported = backend in cap.supported_backends
                enabled = cap.enabled and type_ok and backend_supported
                reason = ""

                if not type_ok:
                    supported_str = ", ".join(dt.value for dt in cap.supported_data_types)
                    reason = (
                        f"Unsupported for data type '{eff_type.value}'. "
                        f"Requires: {supported_str}."
                    )
                elif not cap.enabled:
                    reason = cap.disabled_reason
                elif not backend_supported:
                    reason = f"Local inference is not supported by {cap.display_name}."

                candidate_models: List[Dict[str, Any]] = []
                seen_ids: set[str] = set()
                for mid in [*cap.required_models, *cap.optional_models]:
                    if mid in models_by_id and mid not in seen_ids:
                        seen_ids.add(mid)
                        candidate_models.append(models_by_id[mid])
                if not candidate_models:
                    for mid, mdata in models_by_id.items():
                        if cap.method.value in mdata["methods"] and mid not in seen_ids:
                            seen_ids.add(mid)
                            candidate_models.append(mdata)

                options.append(
                    {
                        "module_id": cap.module_id,
                        "display_name": cap.display_name,
                        "method": cap.method.value,
                        "method_label": _METHOD_LABELS.get(cap.method, cap.method.value),
                        "backend": backend.value,
                        "enabled": enabled,
                        "disabled_reason": reason,
                        "description": cap.description,
                        "when_to_use": cap.when_to_use,
                        "output_shape_types": [st.value for st in cap.output_shape_types],
                        "models": candidate_models,
                        "parameters": [p.model_dump() for p in cap.parameters],
                        "uses_sequential_pipeline": cap.uses_sequential_pipeline,
                        "scene_branches": _branches_for_method(cap.method.value),
                    }
                )

        # Explicitly report genuinely unsupported 3D and not-yet-implemented methods with honest explanations.
        unregistered_explanations: List[tuple[AnnotationMethod, List[DataType], str]] = [
            (
                AnnotationMethod.DETECTION_3D,
                [DataType.POINTCLOUD_3D],
                "Disabled: no functional 3D point cloud / LiDAR detection implementation exists in the consolidated workspace.",
            ),
            (
                AnnotationMethod.SEGMENTATION_3D,
                [DataType.POINTCLOUD_3D],
                "Disabled: no functional 3D point cloud segmentation implementation exists in the consolidated workspace.",
            ),
        ]

        for method, dtypes, msg in unregistered_explanations:
            if method in covered_methods:
                continue
            for backend in (BackendType.LOCAL,):
                options.append(
                    {
                        "module_id": f"unavailable_{method.value}",
                        "display_name": _METHOD_LABELS[method],
                        "method": method.value,
                        "method_label": _METHOD_LABELS[method],
                        "backend": backend.value,
                        "enabled": False,
                        "disabled_reason": msg,
                        "description": _METHOD_LABELS[method],
                        "when_to_use": "Not available without an implemented 3D point cloud model.",
                        "output_shape_types": ["cuboid"],
                        "models": [],
                        "parameters": [],
                        "uses_sequential_pipeline": False,
                        "scene_branches": _branches_for_method(method.value),
                    }
                )

        rec_domain, rec_branch = _recommend_scene_branch(task_meta, eff_type)
        return {
            "effective_data_type": eff_type.value,
            "recommended_domain": rec_domain,
            "recommended_branch": rec_branch,
            "taxonomy": SCENE_TAXONOMY,
            "options": options,
            "has_enabled_option": any(opt["enabled"] for opt in options),
        }
