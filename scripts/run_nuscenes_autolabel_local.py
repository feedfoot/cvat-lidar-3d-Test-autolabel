#!/usr/bin/env python3
"""Run Pose-Frustum-3D (nuScenes profile) against a local CVAT 3D task and upload cuboids."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.server import PlatformContainer, create_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label a prepared nuScenes CVAT 3D task.")
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes_cvat")
    parser.add_argument("--confidence", type=float, default=0.0)
    parser.add_argument("--merge-mode", default="safe_append")
    parser.add_argument("--output-mode", default="tracks")
    parser.add_argument("--vlm-mode", default="direction", choices=["off", "direction"],
                        help="direction: ask the Gemini API (paid) for vehicle headings, as Auto Label does")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()

    manifest_path = args.out_dir / args.scene / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_id = manifest.get("task_id")
    if not task_id:
        raise RuntimeError(f"No task_id recorded in {manifest_path}; run nuscenes_prepare_cvat_task.py --create-task first.")

    settings = load_settings(root_dir=PROJECT_ROOT)
    app = create_app(PlatformContainer(settings=settings))

    with TestClient(app) as tc:
        ins_resp = tc.post("/api/cvat/inspect", json={"task_id": int(task_id)})
        if ins_resp.status_code != 200:
            raise RuntimeError(f"Inspect failed HTTP {ins_resp.status_code}: {ins_resp.text}")
        ins = ins_resp.json()
        assert ins["task"]["data_type"] == "3d_pointcloud", f"Unexpected data_type: {ins['task']['data_type']}"
        det3d = next((o for o in ins["capabilities"]["options"] if o["module_id"] == "det_lidar_3d"), None)
        assert det3d and det3d["enabled"], f"det_lidar_3d disabled: {det3d}"
        print(
            f"Inspected Task #{task_id}: {ins['task']['task_name']} | "
            f"frames={len(ins['task']['active_frames'])} | labels={len(ins['task']['labels'])}"
        )

        job_resp = tc.post(
            "/api/jobs",
            json={
                "task_id": int(task_id),
                "module_id": "det_lidar_3d",
                "backend_type": "local",
                "params": {
                    "output_mode": args.output_mode,
                    "confidence": args.confidence,
                    "vlm_mode": args.vlm_mode,
                },
            },
        )
        if job_resp.status_code != 200:
            raise RuntimeError(f"Start job failed HTTP {job_resp.status_code}: {job_resp.text}")
        job_id = job_resp.json()["job_id"]
        print(f"Started job {job_id} ...")

        deadline = time.time() + args.timeout
        last_seen = (-1, "")
        final_st = None
        while time.time() < deadline:
            st = tc.get(f"/api/jobs/{job_id}").json()
            cur = (int(st.get("processed_frames", 0)), str(st.get("state", "")))
            if cur != last_seen:
                print(
                    f"  state={cur[1]} processed={cur[0]}/{st.get('total_frames')} "
                    f"generated={st.get('generated_count')} failed={st.get('failed_frames')}"
                )
                last_seen = cur
            if st["state"] in ("completed", "failed", "cancelled"):
                final_st = st
                break
            time.sleep(1.0)

        if final_st is None:
            raise TimeoutError(f"Job {job_id} timed out after {args.timeout}s.")
        if final_st["state"] != "completed":
            raise RuntimeError(f"Job {job_id} ended with state={final_st['state']}: {final_st.get('error')}")

        up_resp = tc.post(
            f"/api/jobs/{job_id}/upload",
            json={"merge_mode": args.merge_mode, "chunk_size": 100},
        )
        if up_resp.status_code != 200:
            raise RuntimeError(f"Upload failed HTTP {up_resp.status_code}: {up_resp.text}")
        up_data = up_resp.json()
        rcpt = up_data["receipt"]
        val_rep = up_data["validation_report"]
        print(
            f"Upload complete: created_shapes={len(rcpt['created_shape_ids'])}, "
            f"created_tracks={len(rcpt['created_track_ids'])}, "
            f"duplicates_skipped={val_rep.get('duplicate_skipped', 0)}"
        )

        manifest["run_job_id"] = job_id
        manifest["run_workspace_dir"] = final_st["workspace_dir"]
        manifest["upload_receipt_id"] = rcpt["receipt_id"]
        manifest["created_shape_ids_count"] = len(rcpt["created_shape_ids"])
        manifest["created_track_ids_count"] = len(rcpt["created_track_ids"])
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Updated manifest -> {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
