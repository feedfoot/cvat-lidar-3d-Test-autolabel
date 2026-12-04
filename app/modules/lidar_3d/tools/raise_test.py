"""Test tool: raise boxes by a fixed height (10 cm by default).

It exists to exercise the whole path of a tool (UI -> sidecar -> point clouds -> preview -> Apply -> one
undo step) before the real tools land. The report counts the points in each box before and after, so a
run also proves the frame's point cloud was read.
"""

from __future__ import annotations

from typing import Any, Dict, List

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.tools.base import Proposal, ToolContext, ToolInput, ToolResult, ToolSpec
from app.modules.lidar_3d.tools.boxes import box9_to_points, points_in_box

DEFAULT_DZ_M = 0.10
MAX_DZ_M = 1.0


def run(ctx: ToolContext, req: ToolInput) -> ToolResult:
    dz = float(req.options.get("dz", DEFAULT_DZ_M))
    if not abs(dz) <= MAX_DZ_M:
        raise ConfigurationError(f"dz must be within ±{MAX_DZ_M} m, got {dz}.")
    if not req.boxes:
        raise ConfigurationError("No box to raise: select a cuboid first.")

    clouds = ctx.clouds_for(sorted({b.frame for b in req.boxes}))
    proposals: List[Proposal] = []
    report: List[Dict[str, Any]] = []
    before_total = after_total = 0
    for box in sorted(req.boxes, key=lambda b: (b.frame, b.client_id)):
        before = box.box9
        after = before.copy()
        after[2] += dz
        points = clouds[box.frame].points
        n_before = int(points_in_box(points, before).sum())
        n_after = int(points_in_box(points, after).sum())
        before_total += n_before
        after_total += n_after
        proposals.append(Proposal(box.client_id, box.frame, box9_to_points(after, box.points)))
        report.append({
            "client_id": box.client_id,
            "frame": box.frame,
            "label": box.label,
            "points_before": n_before,
            "points_after": n_after,
            "dz": round(dz, 3),
        })

    frames = len({p.frame for p in proposals})
    summary = (
        f"Raised {len(proposals)} box(es) by {dz * 100:.0f} cm on {frames} frame(s). "
        f"Points in box {before_total} → {after_total}."
    )
    return ToolResult(proposals=proposals, report=report, summary=summary)


SPEC = ToolSpec(id="raise-test", title="Raise box 10 cm (test)", run=run, dev_only=True)
