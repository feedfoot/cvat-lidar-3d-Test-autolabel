"""GĐ1: measure how well a VLM guesses view direction and size of nuScenes objects, on GT boxes.

Stages (run in order; each reads what the previous one wrote under --out-dir):

    python scripts/vlm_probe_gt.py --dataroot <nuscenes> --stage sample   # fixed, seeded object sample
    python scripts/vlm_probe_gt.py --dataroot <nuscenes> --stage images   # camera choice, green box, 2 variants
    python scripts/vlm_probe_gt.py --dataroot <nuscenes> --stage probe --limit 10 --effort high   # paid API

The probe calls the Claude API: cached in workspaces/vlm_cache/probe.jsonl, so a rerun costs nothing.
Nothing is sent to the API but nuScenes camera images and the prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_eval import STATIC_SPEED_MPS  # noqa: E402
from app.modules.lidar_3d.nuscenes_pipeline import _box_corners_3d  # noqa: E402
from app.modules.lidar_3d.nuscenes_profile import wrap_angle  # noqa: E402
from app.modules.lidar_3d.qc_rules import _PRIORS  # noqa: E402
from scripts.vlm_probe_prompt import OUTPUT_SCHEMA, PROMPT_VERSION, build_prompt  # noqa: E402

MODEL = "claude-opus-5-5"
# Claude Opus 5.5, USD per 1M tokens (Batches API: half).
PRICE_IN, PRICE_OUT = 4.0, 20.0

GROUPS = ("parked_car", "moving_car", "pedestrian", "two_wheeler", "truck_bus")
DIST_BINS: Tuple[Tuple[float, float], ...] = ((0.0, 20.0), (20.0, 40.0), (40.0, math.inf))
PER_CELL = 20
SEED = 0
MIN_VISIBILITY = 2  # nuScenes visibility tokens '1'..'4' (0-40%, 40-60%, 60-80%, 80-100%)
MIN_Z_M = 0.25  # same near-plane cut as project_lidar_points_to_cam
VARIANTS = ("full", "crop")
CROP_SCALE = 3.0
CROP_MIN_PX = 512
MAX_SIDE_PX = 1568
GREEN = (0, 255, 0)

OUT_DIR = PROJECT_ROOT / "workspaces" / "vlm_probe"
CACHE_PATH = PROJECT_ROOT / "workspaces" / "vlm_cache" / "probe.jsonl"


# ---------------------------------------------------------------- view labels


def camera_center_lidar(T_lidar_to_cam: np.ndarray) -> np.ndarray:
    """Camera centre in the LIDAR_TOP frame: -R^T t."""
    R, t = T_lidar_to_cam[:3, :3], T_lidar_to_cam[:3, 3]
    return -R.T @ t


def ray_azimuth(cam_center: Sequence[float], obj_center: Sequence[float]) -> float:
    """phi: azimuth of the ray camera -> object, seen from above (LIDAR_TOP x/y)."""
    return math.atan2(float(obj_center[1]) - float(cam_center[1]), float(obj_center[0]) - float(cam_center[0]))


def view_label(yaw: float, phi: float) -> str:
    """Which side of the object the camera sees. alpha = yaw - phi; alpha 0 = object heads away (rear)."""
    a = wrap_angle(yaw - phi)
    if abs(a) <= math.pi / 4:
        return "rear"
    if abs(a) >= 3 * math.pi / 4:
        return "front"
    return "left_side" if a > 0 else "right_side"


def label_to_yaw(label: str, phi: float) -> Optional[float]:
    offsets = {"rear": 0.0, "front": math.pi, "left_side": math.pi / 2, "right_side": -math.pi / 2}
    return None if label not in offsets else wrap_angle(phi + offsets[label])


# ---------------------------------------------------------------- sampling


def object_group(gt: Dict[str, Any]) -> Optional[str]:
    cls = gt["category"]
    if cls == "car":
        if gt.get("velocity") is None:
            return None  # no speed estimate (single-annotation instance): neither parked nor moving
        return "parked_car" if math.hypot(*gt["velocity"]) < STATIC_SPEED_MPS else "moving_car"
    if cls == "pedestrian":
        return "pedestrian"
    if cls in ("bicycle", "motorcycle"):
        return "two_wheeler"
    if cls in ("truck", "bus"):
        return "truck_bus"
    return None


def distance_bin(box: Sequence[float]) -> int:
    r = math.hypot(float(box[0]), float(box[1]))
    return next(i for i, (lo, hi) in enumerate(DIST_BINS) if lo <= r < hi)


def is_candidate(gt: Dict[str, Any]) -> bool:
    vis = gt.get("visibility_token") or "0"
    return int(vis) >= MIN_VISIBILITY and int(gt.get("num_lidar_pts", 0)) >= 1


def sample_objects(candidates: List[Dict[str, Any]], per_cell: int, seed: int) -> List[Dict[str, Any]]:
    """One random box per instance, then up to ``per_cell`` instances per (group, distance bin)."""
    rng = random.Random(seed)
    by_instance: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        by_instance.setdefault(c["instance_token"], []).append(c)
    chosen = [rng.choice(boxes) for _inst, boxes in sorted(by_instance.items())]
    cells: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for c in chosen:
        cells.setdefault((c["group"], c["dist_bin"]), []).append(c)
    out: List[Dict[str, Any]] = []
    for key in sorted(cells):
        pool = cells[key]
        out.extend(rng.sample(pool, min(per_cell, len(pool))))
    return out


def collect_candidates(ds: NuScenesMini) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for scene in ds.scene_names():
        night = "night" in str(ds.scenes_by_name[scene].get("description", "")).lower()
        for tok in ds.scene_sample_tokens(scene):
            for gt in ds.load_gt(tok):
                group = object_group(gt)
                if group is None or not is_candidate(gt):
                    continue
                out.append({
                    "sample_token": tok, "scene": scene, "night": night, "group": group,
                    "dist_bin": distance_bin(gt["box"]), "category": gt["category"],
                    "instance_token": gt["instance_token"], "box": gt["box"],
                    "visibility": int(gt["visibility_token"]), "num_lidar_pts": int(gt["num_lidar_pts"]),
                })
    return out


# ---------------------------------------------------------------- camera and images


def box_2d(box7: Sequence[float], K: np.ndarray, T_lidar_to_cam: np.ndarray, width: int, height: int
           ) -> Optional[Tuple[float, float, float, float]]:
    """2D box of the projected corners in front of the camera, clipped to the image; None if not visible."""
    corners = _box_corners_3d(box7)
    pts = (T_lidar_to_cam @ np.hstack([corners, np.ones((8, 1))]).T)[:3]
    front = pts[2] > MIN_Z_M
    if int(front.sum()) < 1:
        return None
    uv = (K @ pts[:, front]) / pts[2, front]
    x1, x2 = np.clip([uv[0].min(), uv[0].max()], 0, width)
    y1, y2 = np.clip([uv[1].min(), uv[1].max()], 0, height)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def best_camera(box7: Sequence[float], cameras: Dict[str, Any]) -> Optional[Tuple[str, Tuple[float, float, float, float]]]:
    best: Optional[Tuple[str, Tuple[float, float, float, float]]] = None
    best_area = 0.0
    for name, cam in sorted(cameras.items()):
        b = box_2d(box7, cam.K, cam.T_lidar_to_cam, cam.width, cam.height)
        if b is not None and (b[2] - b[0]) * (b[3] - b[1]) > best_area:
            best, best_area = (name, b), (b[2] - b[0]) * (b[3] - b[1])
    return best


def crop_window(b: Sequence[float], width: int, height: int) -> Tuple[int, int, int, int]:
    """Box grown x3 around its centre, each side at least CROP_MIN_PX, shifted to stay inside the image."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w = min(width, max(CROP_MIN_PX, (b[2] - b[0]) * CROP_SCALE))
    h = min(height, max(CROP_MIN_PX, (b[3] - b[1]) * CROP_SCALE))
    x1 = int(round(min(max(cx - w / 2, 0), width - w)))
    y1 = int(round(min(max(cy - h / 2, 0), height - h)))
    return x1, y1, x1 + int(round(w)), y1 + int(round(h))


def render_variant(image: np.ndarray, b: Sequence[float], variant: str) -> np.ndarray:
    img = image.copy()
    cv2.rectangle(img, (int(round(b[0])), int(round(b[1]))), (int(round(b[2])), int(round(b[3]))), GREEN, 2)
    if variant == "crop":
        x1, y1, x2, y2 = crop_window(b, img.shape[1], img.shape[0])
        img = img[y1:y2, x1:x2]
    elif variant != "full":
        raise ValueError(f"Unknown image variant {variant!r}")
    scale = MAX_SIDE_PX / max(img.shape[:2])
    if scale < 1.0:
        img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return img


def image_name(obj: Dict[str, Any], variant: str) -> str:
    return f"{obj['sample_token']}_{obj['camera']}_{obj['instance_token']}_{variant}.jpg"


# ---------------------------------------------------------------- API call and cache


def cache_key(obj: Dict[str, Any], variant: str, model: str, effort: str) -> str:
    return "|".join((obj["sample_token"], obj["camera"], obj["instance_token"], variant, PROMPT_VERSION, model, effort))


def load_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return {rec["key"]: rec for rec in (json.loads(line) for line in f if line.strip())}


def append_cache(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def request_params(obj: Dict[str, Any], jpeg: bytes, effort: str, model: str = MODEL) -> Dict[str, Any]:
    prior = _PRIORS[obj["category"]]
    return {
        "model": model,
        "max_tokens": 16000,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(jpeg).decode("ascii")}},
                {"type": "text", "text": build_prompt(obj["category"], prior)},
            ],
        }],
    }


def parse_response(message: Any) -> Dict[str, Any]:
    """Answer, or the reason there is none. Never guesses a missing answer."""
    usage = {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}
    if message.stop_reason != "end_turn":
        details = getattr(message, "stop_details", None)
        return {"error": f"stop_reason={message.stop_reason}", "stop_details": str(details) if details else None,
                "usage": usage}
    text = next((b.text for b in message.content if b.type == "text"), None)
    try:
        answer = json.loads(text) if text is not None else None
    except json.JSONDecodeError as exc:
        return {"error": f"invalid JSON: {exc}", "raw": text, "usage": usage}
    if answer is None:
        return {"error": "no text block", "usage": usage}
    return {"answer": answer, "usage": usage}


def cost_usd(usage: Dict[str, int], batch: bool = False) -> float:
    full = (usage["input_tokens"] * PRICE_IN + usage["output_tokens"] * PRICE_OUT) / 1e6
    return full / 2 if batch else full


def probe(client: Any, objects: Iterable[Dict[str, Any]], image_dir: Path, effort: str,
          cache_path: Path = CACHE_PATH, model: str = MODEL) -> List[Dict[str, Any]]:
    """One synchronous call per (object, variant) not yet cached. Returns the records, cached or new."""
    cache = load_cache(cache_path)
    records: List[Dict[str, Any]] = []
    for obj in objects:
        for variant in VARIANTS:
            key = cache_key(obj, variant, model, effort)
            if key not in cache:
                jpeg = (image_dir / image_name(obj, variant)).read_bytes()
                start = time.time()
                try:
                    result = parse_response(client.messages.create(**request_params(obj, jpeg, effort, model)))
                except Exception as exc:  # API errors are recorded, not retried here (the SDK retries 429/5xx)
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                cache[key] = {"key": key, "seconds": round(time.time() - start, 2), **result}
                append_cache(cache_path, cache[key])
            records.append(cache[key])
    return records


# ---------------------------------------------------------------- stages


def stage_sample(ds: NuScenesMini, out_dir: Path) -> None:
    objects = sample_objects(collect_candidates(ds), PER_CELL, SEED)
    counts: Dict[str, List[int]] = {g: [0] * len(DIST_BINS) for g in GROUPS}
    for o in objects:
        counts[o["group"]][o["dist_bin"]] += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample.json").write_text(json.dumps(objects, indent=1), encoding="utf-8")
    print(f"[sample] {len(objects)} objects (seed {SEED}, {PER_CELL} per cell) -> {out_dir / 'sample.json'}")
    for g in GROUPS:
        print(f"  {g:<12} <20m={counts[g][0]:3d}  20-40m={counts[g][1]:3d}  >40m={counts[g][2]:3d}")


def stage_images(ds: NuScenesMini, out_dir: Path) -> None:
    objects = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for obj in objects:
        calib = ds.build_frame_calib(obj["sample_token"])
        found = best_camera(obj["box"], calib.cameras)
        if found is None:
            raise ValueError(f"Sample {obj['sample_token']}: object {obj['instance_token']} is in no camera")
        obj["camera"], obj["box2d"] = found[0], [round(v, 1) for v in found[1]]
        cam = calib.cameras[obj["camera"]]
        obj["phi"] = ray_azimuth(camera_center_lidar(cam.T_lidar_to_cam), obj["box"])
        obj["gt_view"] = view_label(obj["box"][6], obj["phi"])
        image = cv2.imread(str(ds.image_paths(obj["sample_token"])[obj["camera"]]))
        if image is None:
            raise FileNotFoundError(f"Sample {obj['sample_token']}: cannot read {obj['camera']} image")
        for variant in VARIANTS:
            cv2.imwrite(str(image_dir / image_name(obj, variant)), render_variant(image, obj["box2d"], variant),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out_dir / "sample.json").write_text(json.dumps(objects, indent=1), encoding="utf-8")
    print(f"[images] {len(objects) * len(VARIANTS)} images -> {image_dir}")


def stage_probe(out_dir: Path, limit: Optional[int], effort: str) -> None:
    import anthropic  # only this stage needs the SDK and a key

    objects = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    if "camera" not in objects[0]:
        raise ValueError("Run --stage images first")
    picked = objects if limit is None else random.Random(SEED).sample(objects, min(limit, len(objects)))
    records = probe(anthropic.Anthropic(), picked, out_dir / "images", effort)
    ok = [r for r in records if "answer" in r]
    spent = sum(cost_usd(r["usage"]) for r in records if "usage" in r)
    print(f"[probe] {len(records)} calls, {len(ok)} answered, {len(records) - len(ok)} errors, ${spent:.3f}")
    if records:
        per_call = spent / len(records)
        n_all = len(objects) * len(VARIANTS)
        print(f"[probe] ${per_call:.4f}/call -> whole sample ({n_all} calls): ${per_call * n_all:.2f} sync, "
              f"${per_call * n_all / 2:.2f} with the Batches API")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["sample", "images", "probe"], required=True)
    parser.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="probe: only this many objects (seeded)")
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="high")
    args = parser.parse_args()
    if args.stage == "probe":
        stage_probe(args.out_dir, args.limit, args.effort)
        return 0
    ds = NuScenesMini(dataroot=args.dataroot, version=args.version)
    (stage_sample if args.stage == "sample" else stage_images)(ds, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
