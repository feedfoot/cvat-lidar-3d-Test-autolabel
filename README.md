# Mi - CVAT 3D LiDAR Auto-Labeling Platform

Focused, non-destructive 3D point cloud cuboid auto-labeling platform natively embedded into CVAT UI (`cvat_ui`) via a slide-over Drawer (`/autolabel/`) and backed by a self-contained Docker sidecar (`cvat_autolabel`, with vendored `pose_frustum/`).

> **Note:** Upstream CVAT (`v2.74.1`) source is **not** committed to this repository. Everything custom lives as lightweight UI overlays/patches (~260 KB) plus the backend sidecar (~1.9 MB).

## Quick Start (Build Locally on Team Machine / Server)

1. Clone this repository and configure local CVAT credentials in `.env` (gitignored, never commit `.env`):
   ```bash
   git clone https://github.com/hungtun/cvat-lidar-3d-autolabel.git
   cd cvat-lidar-3d-autolabel
   cp .env.example .env
   # Set CVAT_USERNAME / CVAT_PASSWORD (or valid CVAT_TOKEN)
   ```

2. Ensure local model weights are placed under `weights/` (gitignored):
   - `weights/yolov8s-worldv2.pt`
   - `weights/yolov8s-seg.pt`
   - `weights/yolov8s-pose.pt`
   - `weights/clip/ViT-B-32.pt`

3. Start core CVAT services if not already running (auto-clones upstream CVAT `v2.74.1` into `.cvat-upstream/` when `CVAT_DIR` is not set, or uses `../cvat` / `~/cvat-day2` if present):
   ```bash
   # On a fresh machine/server, start core CVAT stack first:
   # git clone --branch v2.74.1 --depth 1 https://github.com/cvat-ai/cvat.git .cvat-upstream
   # (cd .cvat-upstream && docker compose up -d)

   # Build & deploy cvat_ui + cvat_autolabel (CPU / Apple Silicon / Linux):
   ./cvat-ui-integration/build-and-deploy.sh

   # Linux server with NVIDIA GPU (CUDA):
   ./cvat-ui-integration/build-and-deploy.sh --gpu
   ```
   - Routes `http://<cvat-host>:8080/autolabel/` to `cvat_autolabel` via Traefik ([docker-compose.autolabel.yml](cvat-ui-integration/docker-compose.autolabel.yml)).
   - Open any CVAT 3D Task or Job at `http://localhost:8080` and click **Auto Label** in the top bar.

4. Optional host dev mode (`http://127.0.0.1:8766`):
   ```bash
   ./run.sh
   ```

## Fast Server Deploy with GHCR Pre-built Images

GitHub Actions ([build-and-push-images.yml](.github/workflows/build-and-push-images.yml)) automatically builds and pushes `ghcr.io/<owner>/cvat-ui:v2.74.1-autolabel` and `ghcr.io/<owner>/cvat-lidar-3d-backend:latest` on every push to `main` (and `:gpu` via manual `workflow_dispatch` with `build_gpu=true`).

1. On the deploy server (first-time setup):
   - Ensure core CVAT `v2.74.1` containers (`cvat_server`, `cvat_db`, `traefik`, ...) are running.
   - If the GHCR packages are private, authenticate once: `docker login ghcr.io`.

2. Pull & update `cvat_ui` + `cvat_autolabel` without building locally:
   ```bash
   git pull
   ./cvat-ui-integration/build-and-deploy.sh --pull

   # Or with NVIDIA GPU image (:gpu) & GPU passthrough:
   ./cvat-ui-integration/build-and-deploy.sh --pull --gpu
   ```

## Capabilities (`autoexpert_3d`)

- **AutoExpert pre-label engine (nuScenes, LIDAR_TOP + 6 cameras):** the module sends the task's nuScenes sample tokens to the AutoExpert GPU worker (`cvat_3d/worker.py` in the AutoExpert repo, `http://autoexpert_worker:8770`), which runs the paper's pipeline on every scene that holds them: finetuned GroundingDINO on the 18 guideline classes → SAM masks → virtual expert (Gemini, view direction + size per object) → v-MHT cuboids with sweep aggregation and geometric scores → tracking-based score refinement. Boxes come back in the global frame and are written as LIDAR_TOP cuboids (`min_score`, default 0.3). Code: `app/modules/lidar_3d/autoexpert_adapter.py`.
- **Pre-label on task creation:** set `AUTOEXPERT_WATCH_PROJECT_ID` to a CVAT project holding the 18 AutoExpert labels (`scripts/autoexpert_create_project.py` makes it and prints the id); the sidecar checks it every 15 s, and for each new task waits for its data, runs AutoExpert and uploads through the merger (safe append, undoable). A CVAT webhook (`create:task` → `/api/webhooks/cvat`, secret `CVAT_WEBHOOK_SECRET`) does the same, but only where CVAT's egress proxy (smokescreen) lets it reach the sidecar: by default it refuses private addresses. `GET /api/webhooks/cvat/status` shows each task's state. Code: `app/pipeline/auto_prelabel.py`.
- **Mi - CVAT Branding & Liquid Glass UI (`cvat-ui-integration/`):** Custom geometric `Mi - CVAT` SVG wordmark, translucent Liquid Glass workspace theme (light/dark modes, toggle via `?glass=off`), and polished sidebars/controls.
- **3D Point Cloud Appearance Controls:** Native CVAT Appearance controls for LiDAR point brightness, point size, colormap mode (`Original`, `Distance`, `Height`, `Intensity`), distance range slider with `30m / 50m / 80m / All` presets, height range filter, 3D→2D camera cuboid projection (`Project selected cuboid only`), `Show distance to ego`, and customizable concentric `Show range rings`.
- **Non-Destructive CVAT Merger:** Chunked `PATCH ?action=create`, 3D BEV IoU deduplication, manual-work preservation, pre-upload snapshots, and one-click Surgical Receipt Undo.
- **Auto QC (`POST /api/qc/run`, dashboard section 5):** Read-only rules on the job's current annotations — abnormal size, box floating / sunk against the local ground (from the frame's point cloud), duplicate boxes, and 180° heading flips inside a track. Each box gets OK / REVIEW / POOR; clicking an issue in the panel jumps CVAT to that frame and selects the box. Code: `app/modules/lidar_3d/qc_rules.py`.
- **Review tools (CVAT UI, `review-tools.patch`):** When a cuboid is selected, the camera panel that sees it best is highlighted as *best view*, and the first panel switches to that camera if none shows it. A review timing log records how long each cuboid stays selected and whether it was edited; `GET /api/review-log/{job_id}/summary` (dashboard section 6) reports seconds per cuboid and the share accepted without an edit, by source (`auto` / `manual`), label and user, with a CSV export.
- **180° flip rate in evaluation:** `evaluate_nuscenes` reports the share of true positives pointing backwards (> 150° heading error) per class, per range bin, for pedestrians + two-wheelers, and for static objects (GT velocity from the nuScenes annotations).
- **Auto QC extras:** `track_size` flags a box much bigger or smaller than the rest of its track; `prelabel_hint` lists untouched prelabels (CVAT source `auto`) with low pipeline confidence (bottom 15% of the job), a non-OK quality flag, or a clamped size, so they are reviewed first. `scripts/qc_tune.py --job-id N` injects synthetic errors into a job and reports QC recall per error kind and the false-alarm rate across thresholds.

## Testing

```bash
./.venv/bin/python -m unittest discover -s tests -v
```
