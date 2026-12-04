"""What every tool takes and returns, and the list of tools the sidecar offers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np

from app.modules.lidar_3d.tools.boxes import points_to_box9
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud, PointCloudCache


@dataclass(frozen=True)
class ToolBox:
    """One box as the UI sees it (unsaved edits included). ``points`` are CVAT cuboid points."""

    client_id: int
    label: str
    frame: int
    points: List[float]
    server_id: Optional[int] = None

    @property
    def box9(self) -> np.ndarray:
        return points_to_box9(self.points)


@dataclass
class ToolInput:
    job_id: int
    boxes: List[ToolBox]
    frame: Optional[int] = None
    frames: Optional[List[int]] = None
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Proposal:
    client_id: int
    frame: int
    points: List[float]


@dataclass
class ToolResult:
    proposals: List[Proposal]
    report: List[Dict[str, Any]]
    summary: str


@dataclass
class ToolContext:
    job_id: int
    clouds: PointCloudCache

    def cloud(self, frame: int) -> FrameCloud:
        return self.clouds.get(self.job_id, frame)

    def clouds_for(self, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        return self.clouds.get_many(self.job_id, frames)


ToolRun = Callable[[ToolContext, ToolInput], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    id: str
    title: str
    run: ToolRun
    # Shown only in development builds of the UI.
    dev_only: bool = False


def registered_tools() -> Dict[str, ToolSpec]:
    """Tools by id. The UI enables a menu entry only when its tool is listed here."""
    from app.modules.lidar_3d.tools import raise_test

    specs = [raise_test.SPEC]
    return {spec.id: spec for spec in specs}
