"""GĐ1: measure how well a VLM guesses view direction and size of nuScenes objects, on GT boxes.

Stages (run in order; each reads what the previous one wrote under --out-dir):

    python scripts/vlm_probe_gt.py --dataroot <nuscenes> --stage sample   # fixed, seeded object sample
    python scripts/vlm_probe_gt.py --dataroot <nuscenes> --stage images   # camera choice, green box, 2 variants
    python scripts/vlm_probe_gt.py --stage probe --limit 10                                  # paid API, 3 models
    python scripts/vlm_probe_gt.py --stage probe --model gemini-3.1-flash-lite --thinking low
    python scripts/vlm_probe_gt.py --stage report                                             # head/tail vs G1

The probe calls the Gemini API (google-genai, Interactions API) one request at a time, with GEMINI_API_KEY from
the environment or the worktree's .env. Use a key with billing on: on the paid tier Google does not use the
data to improve its products. Only nuScenes camera images and the prompt are sent to Google, with store=False (not kept for retrieval).
Answers are cached in workspaces/vlm_cache/probe.jsonl, so a rerun costs nothing; a network or HTTP error
(429, 5xx, timeout) stops the run without caching, and the next run resumes from there.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_eval import STATIC_SPEED_MPS  # noqa: E402
from app.modules.lidar_3d.nuscenes_profile import wrap_angle  # noqa: E402
from app.modules.lidar_3d.qc_rules import _PRIORS  # noqa: E402
from app.modules.lidar_3d.virtual_expert import (  # noqa: E402
    API_KEY_ENV,
    MIN_THINKING,
    PRICES,
    PROMPT_VERSION,
    THINKING_LEVELS,
    VARIANTS,
    api_key,
    append_cache,
    box_2d,
    camera_center_lidar,
    cost_usd,
    label_to_yaw,
    load_cache,
    parse_response,
    ray_azimuth,
    render_variant,
    request_params,
    view_label,
)

# G1 (docs/AUTOEXPERT_PLAN.md): head/tail correct rate per gate group; "car" is parked + moving cars.
G1_THRESHOLDS = {"car": 0.85, "truck_bus": 0.85, "pedestrian": 0.88, "two_wheeler": 0.88}
GATE_GROUP = {"parked_car": "car", "moving_car": "car", "truck_bus": "truck_bus", "pedestrian": "pedestrian",
              "two_wheeler": "two_wheeler"}

GROUPS = ("parked_car", "moving_car", "pedestrian", "two_wheeler", "truck_bus")
DIST_BINS: Tuple[Tuple[float, float], ...] = ((0.0, 20.0), (20.0, 40.0), (40.0, math.inf))
PER_CELL = 20
SEED = 0
MIN_VISIBILITY = 2  # nuScenes visibility tokens '1'..'4' (0-40%, 40-60%, 60-80%, 80-100%)

OUT_DIR = PROJECT_ROOT / "workspaces" / "vlm_probe"
CACHE_PATH = PROJECT_ROOT / "workspaces" / "vlm_cache" / "probe.jsonl"


# ---------------------------------------------------------------- view labels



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



def best_camera(box7: Sequence[float], cameras: Dict[str, Any]) -> Optional[Tuple[str, Tuple[float, float, float, float]]]:
    best: Optional[Tuple[str, Tuple[float, float, float, float]]] = None
    best_area = 0.0
    for name, cam in sorted(cameras.items()):
        b = box_2d(box7, cam.K, cam.T_lidar_to_cam, cam.width, cam.height)
        if b is not None and (b[2] - b[0]) * (b[3] - b[1]) > best_area:
            best, best_area = (name, b), (b[2] - b[0]) * (b[3] - b[1])
    return best



def image_name(obj: Dict[str, Any], variant: str) -> str:
    return f"{obj['sample_token']}_{obj['camera']}_{obj['instance_token']}_{variant}.jpg"


# ---------------------------------------------------------------- API call and cache


def cache_key(obj: Dict[str, Any], variant: str, model: str, thinking: str) -> str:
    return "|".join((obj["sample_token"], obj["camera"], obj["instance_token"], variant, PROMPT_VERSION, model, thinking))




def probe(client: Any, objects: Iterable[Dict[str, Any]], image_dir: Path, model: str, thinking: str,
          cache_path: Path = CACHE_PATH) -> List[Dict[str, Any]]:
    """One call per (object, variant) not yet cached. API, network and timeout errors propagate: nothing cached."""
    cache = load_cache(cache_path)
    records: List[Dict[str, Any]] = []
    for obj in objects:
        for variant in VARIANTS:
            key = cache_key(obj, variant, model, thinking)
            if key not in cache:
                jpeg = (image_dir / image_name(obj, variant)).read_bytes()
                at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                start = time.perf_counter()
                result = parse_response(client.interactions.create(**request_params(obj["category"], jpeg, model, thinking)))
                cache[key] = {"key": key, "model": model, "thinking_level": thinking, "at": at,
                              "seconds": round(time.perf_counter() - start, 2), **result}
                append_cache(cache_path, cache[key])
            records.append(cache[key])
    return records


def summarize(model: str, records: List[Dict[str, Any]], n_all: int) -> str:
    ok = [r for r in records if "answer" in r]
    errors: Dict[str, int] = {}
    for r in records:
        if "answer" not in r:
            errors[r.get("error_type", "other")] = errors.get(r.get("error_type", "other"), 0) + 1
    with_usage = [r for r in records if "usage" in r]
    mean = lambda f: sum(f(r) for r in with_usage) / len(with_usage) if with_usage else 0.0  # noqa: E731
    spent = sum(cost_usd(model, r["usage"]) for r in with_usage)
    per_call = spent / len(records) if records else 0.0
    return (f"[probe] {model}: {len(records)} calls, {len(ok)} valid, errors {errors or '{}'} | "
            f"{mean(lambda r: r.get('seconds', 0.0)):.1f} s/call, tokens in {mean(lambda r: r['usage']['input_tokens']):.0f} "
            f"out {mean(lambda r: r['usage']['output_tokens']):.0f} thinking {mean(lambda r: r['usage']['thought_tokens']):.0f} | "
            f"${spent:.3f} spent, whole sample ({n_all} calls) ~${per_call * n_all:.2f}")



# ---------------------------------------------------------------- report


def head_tail_ok(view: str, phi: float, gt_yaw: float) -> Optional[bool]:
    """True if the VLM's heading is within 90 deg of the GT (head and tail not swapped); None for 'unknown'."""
    yaw = label_to_yaw(view, phi)
    return None if yaw is None else abs(wrap_angle(yaw - gt_yaw)) < math.pi / 2


def size_error(lwh: Sequence[float], gt_lwh: Sequence[float]) -> float:
    """Mean relative error over length, width, height."""
    return sum(abs(float(a) - float(g)) / float(g) for a, g in zip(lwh, gt_lwh)) / 3


def aligned_ase(lwh: Sequence[float], gt_lwh: Sequence[float]) -> float:
    """nuScenes ASE: 1 - IoU of the two boxes with centres and headings aligned."""
    inter = float(np.prod(np.minimum(lwh, gt_lwh)))
    return 1.0 - inter / (float(np.prod(lwh)) + float(np.prod(gt_lwh)) - inter)


def _record_parts(r: Dict[str, Any]) -> Tuple[Tuple[str, str, str], str, str, str]:
    sample, camera, instance, variant, _version, model, thinking = r["key"].split("|")
    return (sample, camera, instance), variant, model, thinking


def breakdown(objects: List[Dict[str, Any]], records: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
    """Head/tail correct per (model, thinking, variant, gate group, value of ``field``) and over all groups
    (group 'all'). ``field``: 'dist' (distance bin) or 'night'."""
    by_obj = {(o["sample_token"], o["camera"], o["instance_token"]): o for o in objects}
    label = {"dist": lambda o: ("<20m", "20-40m", ">40m")[o["dist_bin"]],
             "night": lambda o: "night" if o["night"] else "day"}[field]
    out: Dict[str, Dict[str, Any]] = {}
    for r in records:
        obj_key, variant, model, thinking = _record_parts(r)
        obj = by_obj.get(obj_key)
        if obj is None:
            continue
        ok = "answer" in r and bool(head_tail_ok(r["answer"]["view_direction"], obj["phi"], obj["box"][6]))
        for group in (GATE_GROUP[obj["group"]], "all"):
            c = out.setdefault(f"{model}|{thinking}|{variant}|{group}|{label(obj)}", {"n": 0, "correct": 0})
            c["n"] += 1
            c["correct"] += ok
    for c in out.values():
        c["rate"] = round(c["correct"] / c["n"], 4)
    return dict(sorted(out.items()))


def usage_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per (model, thinking): calls, mean seconds and tokens per call, $ per call and in total."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in records:
        _obj, _variant, model, thinking = _record_parts(r)
        c = out.setdefault(f"{model}|{thinking}", {"calls": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0,
                                                     "thought_tokens": 0, "usd": 0.0})
        c["calls"] += 1
        c["seconds"] += r.get("seconds", 0.0)
        for k in ("input_tokens", "output_tokens", "thought_tokens"):
            c[k] += r["usage"][k]
        c["usd"] += cost_usd(model, r["usage"])
    for c in out.values():
        n = c["calls"]
        c.update({"seconds_per_call": round(c.pop("seconds") / n, 2), "usd_per_call": round(c["usd"] / n, 5),
                  "usd": round(c["usd"], 3)})
        for k in ("input_tokens", "output_tokens", "thought_tokens"):
            c[f"{k}_per_call"] = round(c.pop(k) / n)
    return dict(sorted(out.items()))


def head_tail_report(objects: List[Dict[str, Any]], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per (model, variant, gate group): answers, head/tail correct ('unknown' and errors count as wrong), G1 pass,
    and the mean size error of the VLM next to the class prior's."""
    by_obj = {(o["sample_token"], o["camera"], o["instance_token"]): o for o in objects}
    cells: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in records:
        sample, camera, instance, variant, _version, model, thinking = r["key"].split("|")
        obj = by_obj.get((sample, camera, instance))
        if obj is None:
            continue
        c = cells.setdefault((model, thinking, variant, GATE_GROUP[obj["group"]]),
                             {"n": 0, "correct": 0, "unknown": 0, "errors": 0, "size_vlm": [], "size_prior": [],
                              "ase_vlm": [], "ase_prior": []})
        c["n"] += 1
        if "answer" not in r:
            c["errors"] += 1
            continue
        ok = head_tail_ok(r["answer"]["view_direction"], obj["phi"], obj["box"][6])
        c["unknown"] += ok is None
        c["correct"] += bool(ok)
        dims = r["answer"]["dimensions"]
        gt_lwh = obj["box"][3:6]
        c["size_vlm"].append(size_error((dims["length"], dims["width"], dims["height"]), gt_lwh))
        c["size_prior"].append(size_error(_PRIORS[obj["category"]], gt_lwh))
        c["ase_vlm"].append(aligned_ase((dims["length"], dims["width"], dims["height"]), gt_lwh))
        c["ase_prior"].append(aligned_ase(_PRIORS[obj["category"]], gt_lwh))
    group_size: Dict[str, int] = {}
    for o in objects:
        group_size[GATE_GROUP[o["group"]]] = group_size.get(GATE_GROUP[o["group"]], 0) + 1
    out: Dict[str, Any] = {}
    for (model, thinking, variant, group), c in sorted(cells.items()):
        rate = c["correct"] / c["n"]
        complete = c["n"] == group_size[group]
        out[f"{model}|{thinking}|{variant}|{group}"] = {
            "model": model, "thinking": thinking, "variant": variant, "group": group, "n": c["n"], "correct": c["correct"],
            "unknown": c["unknown"], "errors": c["errors"], "rate": round(rate, 4),
            "complete": complete, "g1_pass": complete and rate >= G1_THRESHOLDS[group],
            "size_err_vlm": round(float(np.mean(c["size_vlm"])), 4) if c["size_vlm"] else None,
            "size_err_prior": round(float(np.mean(c["size_prior"])), 4) if c["size_prior"] else None,
            "ase_vlm": round(float(np.mean(c["ase_vlm"])), 4) if c["ase_vlm"] else None,
            "ase_prior": round(float(np.mean(c["ase_prior"])), 4) if c["ase_prior"] else None,
        }
    return out


def cheapest_passing(report: Dict[str, Any]) -> Dict[str, Optional[Tuple[str, str, str]]]:
    """Per gate group: the cheapest (model, thinking, variant) that passes G1 on the whole group, or None.
    Thinking levels of one model are ordered as in THINKING_LEVELS (lower first)."""
    by_price = sorted(PRICES, key=lambda m: PRICES[m])
    out: Dict[str, Optional[Tuple[str, str, str]]] = {}
    for group in G1_THRESHOLDS:
        passing = [(by_price.index(c["model"]), THINKING_LEVELS[c["model"]].index(c["thinking"]), -c["rate"],
                    c["model"], c["thinking"], c["variant"]) for c in report.values()
                   if c["group"] == group and c["g1_pass"] and c["model"] in PRICES]
        out[group] = min(passing)[3:] if passing else None
    return out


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


def stage_probe(out_dir: Path, limit: Optional[int], models: Sequence[str], thinking: Optional[str],
                client: Any = None, groups: Optional[Sequence[str]] = None) -> None:
    unknown = [m for m in models if m not in PRICES]
    if unknown:
        raise SystemExit(f"Unknown model(s) {unknown}; choose from {sorted(PRICES)}")
    bad_level = [m for m in models if thinking is not None and thinking not in THINKING_LEVELS[m]]
    if bad_level:
        raise SystemExit(f"thinking_level {thinking!r} is not allowed for {bad_level}; see THINKING_LEVELS")
    bad_groups = sorted(set(groups or ()) - set(GROUPS))
    if bad_groups:
        raise SystemExit(f"Unknown group(s) {bad_groups}; choose from {list(GROUPS)}")
    objects = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    if not objects or "camera" not in objects[0]:
        raise ValueError(f"{out_dir / 'sample.json'} has no imaged objects: run --stage sample and --stage images first")
    if client is None:
        key = api_key()  # before any call
        from google import genai  # only this stage needs the SDK

        client = genai.Client(api_key=key)
    pool = [o for o in objects if groups is None or o["group"] in groups]
    picked = pool if limit is None else random.Random(SEED).sample(pool, min(limit, len(pool)))
    n_all = len(pool) * len(VARIANTS)
    for model in models:
        records = probe(client, picked, out_dir / "images", model, thinking or MIN_THINKING[model])
        print(summarize(model, records, n_all))


def stage_report(out_dir: Path, cache_path: Path = CACHE_PATH) -> None:
    objects = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    records = [r for r in load_cache(cache_path).values() if r["key"].split("|")[4] == PROMPT_VERSION]
    report = head_tail_report(objects, records)
    full = {"by_group": report, "by_dist": breakdown(objects, records, "dist"),
            "by_night": breakdown(objects, records, "night"), "usage": usage_report(records),
            "cheapest_passing": cheapest_passing(report)}
    (out_dir / "report.json").write_text(json.dumps(full, indent=1), encoding="utf-8")
    print(f"[report] head/tail correct ('unknown' and errors count as wrong), prompt {PROMPT_VERSION}")
    print(f"  {'model':<22} {'think':<7} {'variant':<5} {'group':<12} {'n':>4} {'correct':>8} {'unk':>4} {'G1':>9}"
          f" {'size err VLM':>13} {'prior':>6} {'ASE VLM':>8} {'prior':>6}")
    for c in report.values():
        verdict = ("pass" if c["g1_pass"] else "fail") if c["complete"] else "part"
        gate = f"{verdict} {G1_THRESHOLDS[c['group']]:.0%}"
        print(f"  {c['model']:<22} {c['thinking']:<7} {c['variant']:<5} {c['group']:<12} {c['n']:4d} {c['rate']:8.1%} {c['unknown']:4d}"
              f" {gate:>9} {c['size_err_vlm'] or 0:13.1%} {c['size_err_prior'] or 0:6.1%}"
              f" {c['ase_vlm'] or 0:8.3f} {c['ase_prior'] or 0:6.3f}")
    for key, u in full["usage"].items():
        print(f"  {key:<30} {u['calls']:5d} calls {u['seconds_per_call']:5.1f} s tokens in/out/thinking "
              f"{u['input_tokens_per_call']}/{u['output_tokens_per_call']}/{u['thought_tokens_per_call']} "
              f"${u['usd_per_call']:.5f}/call ${u['usd']:.3f} total")
    print(f"  breakdowns by distance and day/night: {out_dir / 'report.json'}")
    for group, pick in cheapest_passing(report).items():
        print(f"  cheapest passing G1 for {group}: {' / '.join(pick) if pick else 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["sample", "images", "probe", "report"], required=True)
    parser.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="probe: only this many objects (seeded)")
    parser.add_argument("--model", nargs="+", default=list(PRICES), help=f"probe: one or more of {', '.join(PRICES)}")
    parser.add_argument("--groups", nargs="+", default=None, help=f"probe: only these groups ({', '.join(GROUPS)})")
    parser.add_argument("--thinking", default=None, help="probe: thinking_level (default: the model's lowest)")
    args = parser.parse_args()
    if args.stage == "probe":
        stage_probe(args.out_dir, args.limit, args.model, args.thinking, groups=args.groups)
        return 0
    if args.stage == "report":
        stage_report(args.out_dir)
        return 0
    ds = NuScenesMini(dataroot=args.dataroot, version=args.version)
    (stage_sample if args.stage == "sample" else stage_images)(ds, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
