# CVAT 3D LiDAR Auto-Labeling Tool — Architecture

**Target Platform:** Containerized CVAT 3D Auto-Labeling Sidecar + Native CVAT UI Drawer  
**Primary Stack:** Python 3.11/3.13 · FastAPI · Uvicorn · Pydantic v2 · PyTorch / Ultralytics · Pose-Frustum-3D · React/AntD Drawer inside `cvat-ui` · Traefik v3

```mermaid
flowchart TD
    subgraph Browser ["Browser (Same-Origin CVAT UI + Embedded Drawer)"]
        CVAT["CVAT Web UI (:8080)<br/>(Native AutoLabelButton + AntD Drawer + VF Overlay)"]
        UI["Embedded 3D Dashboard iframe<br/>(/autolabel/?task_id=...&job_id=...)"]
        CVAT -->|"Same-origin /autolabel/ + COEP credentialless"| UI
    end

    subgraph App ["Docker Sidecar Backend (cvat_autolabel:8766 behind Traefik)"]
        API["FastAPI Control Plane & RunStore"]
        REG["Capability Registry (det_lidar_3d ONLY)"]
        MOD["app/modules/lidar_3d/<br/>(nuScenes LIDAR_TOP + 6 cameras, LiDAR-First)"]
        MERGER["Validator, 3D BEV Dedup & Surgical Merger"]
        API --> REG --> MOD --> MERGER
    end

    UI <-->|"HTTP JSON"| API
    MERGER -->|"Chunked PATCH ?action=create / delete"| CVATServer["CVAT Server (:8080)"]
```

## Project Layout

```text
cvat-lidar-3d-autolabel/
├── Dockerfile.backend
├── cvat-ui-integration/
│   ├── autolabel-ui.patch
│   ├── build-and-deploy.sh
│   ├── docker-compose.autolabel.yml
│   ├── docker-compose.autolabel.gpu.yml
│   ├── docker-compose.autolabel.pose-frustum.yml
│   ├── Dockerfile.cvat-ui
│   └── src/components/common/auto-label-button.tsx
├── app/
│   ├── main.py / server.py
│   ├── backends/
│   ├── config/
│   ├── core/
│   ├── cvat/
│   ├── modules/lidar_3d/
│   ├── pipeline/
│   └── ui/
├── scripts/
├── weights/                  # gitignored (.pt): yolov8s-seg, yolov8s-pose, yolov8s-worldv2, clip/ViT-B-32
└── tests/
```
