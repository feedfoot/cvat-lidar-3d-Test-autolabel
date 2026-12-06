#!/usr/bin/env python3
"""Offline nuScenes GT prior extraction, 2D detection caching, tuning, and evaluation.

Strictly separates train/val splits:
- ``priors`` & ``tune`` run ONLY on ``mini_train`` (8 scenes).
- ``eval`` reports held-out ``mini_val`` (``scene-0103``, ``scene-0916``)
  plus ``scene-0061`` (first 10 frames matching CVAT Task #56).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from app.modules.lidar_3d.nuscenes_dataset import (
    MINI_TRAIN_SCENES,
    MINI_VAL_SCENES,
    NuScenesMini,
)
from app.modules.lidar_3d.autoexpert_results import AUTHOR_SCORE_THRESHOLD, author_preds
from app.modules.lidar_3d.nuscenes_detector2d import NuScenesDetector2D
from app.modules.lidar_3d.nuscenes_eval import (
    CLASS_RANGE_M,
    LT3D_CLASS_RANGE_M,
    LT3D_MIN_PRECISION,
    LT3D_MIN_RECALL,
    evaluate_nuscenes,
    evaluate_ready_boxes,
    evaluate_temporal_and_overlap,
    format_eval_table,
)
from app.modules.lidar_3d.nuscenes_pipeline import (
    DEFAULT_CLASS_PRIORS,
    TUNED_CONFIG_PATH,
    NuScenesFrustumPipeline,
    NuScenesPipelineConfig,
    load_tuned_config,
)
from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker, apply_strict_non_overlap_nms
from app.modules.lidar_3d.nuscenes_profile import (
    LT3D_CLASSES,
    LT3D_TO_DET,
    NUSC_CATEGORY_TO_LT3D,
    NUSC_DET_CLASSES,
    parse_nuscenes_pcd_header,
)
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.sequence_postprocess import postprocess_sequence
from app.modules.lidar_3d.virtual_expert import (
    EXPERT_MODES,
    PIPELINE_CACHE_PATH,
    VLM_MODES,
    VirtualExpert,
    make_expert,
)

PENDING_PATH = PIPELINE_CACHE_PATH.with_name("pending.jsonl")

EVAL_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "eval"
CACHE_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "cache" / "det2d"


def _cuboid_pts_to_box7(pts: List[float]) -> List[float]:
    arr = np.asarray(pts[:16], dtype=np.float64)
    return [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[6]), float(arr[7]), float(arr[8]), float(arr[5])]


_LEGACY_CLS_MAP: Dict[str, str] = {
    "car": "car",
    "van": "car",
    "automobile": "car",
    "truck": "truck",
    "bus": "bus",
    "trailer": "trailer",
    "construction_vehicle": "construction_vehicle",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "cyclist": "bicycle",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "traffic_cone": "traffic_cone",
    "barrier": "barrier",
}


def _normalize_eval_cls(raw: str) -> str:
    low = str(raw).strip().lower()
    if "." in low:
        low = low.split(".")[-1]
    return _LEGACY_CLS_MAP.get(low, low)


def _preds_to_eval_dicts(preds: List[CuboidPrediction3D]) -> List[Dict[str, Any]]:
    return [
        {
            "category": _normalize_eval_cls(p.cls_type),
            "confidence": float(p.confidence),
            "box": _cuboid_pts_to_box7(p.cuboid_points),
            "track_id": int(p.track_id),
        }
        for p in preds
    ]


def stage_priors(ds: NuScenesMini, out_dir: Path) -> Dict[str, Any]:
    """Compute true nuScenes GT size priors strictly on ``mini_train``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = ds.split_sample_tokens("mini_train")
    dims_by_cls: Dict[str, List[List[float]]] = {c: [] for c in NUSC_DET_CLASSES}
    pts_by_cls: Dict[str, List[int]] = {c: [] for c in NUSC_DET_CLASSES}

    for tok in tokens:
        for gt in ds.load_gt(tok):
            cls_name = gt["category"]
            box = gt["box"]
            r = (box[0] ** 2 + box[1] ** 2) ** 0.5
            n_pts = int(gt.get("num_lidar_pts", 0)) + int(gt.get("num_radar_pts", 0))
            if r > CLASS_RANGE_M.get(cls_name, 50.0) or n_pts < 1:
                continue
            dims_by_cls[cls_name].append([float(box[3]), float(box[4]), float(box[5])])
            pts_by_cls[cls_name].append(int(gt.get("num_lidar_pts", 0)))

    summary: Dict[str, Any] = {}
    print(f"=== mini_train GT Size Priors ({len(tokens)} frames) ===")
    print(f"{'Class':<22} {'N':>5} {'Med[l,w,h]':<22} {'P10[l,w,h]':<22} {'P90[l,w,h]':<22} {'MedPts':>6}")
    print("-" * 104)
    for cls_name in NUSC_DET_CLASSES:
        arr = np.asarray(dims_by_cls[cls_name], dtype=np.float64)
        if len(arr) == 0:
            summary[cls_name] = {
                "count": 0,
                "median_lwh": list(DEFAULT_CLASS_PRIORS[cls_name]),
            }
            print(f"{cls_name:<22} {0:5d} {'n/a':<22}")
            continue
        med = np.median(arr, axis=0)
        p10 = np.percentile(arr, 10, axis=0)
        p90 = np.percentile(arr, 90, axis=0)
        med_pts = int(np.median(pts_by_cls[cls_name]))
        summary[cls_name] = {
            "count": int(len(arr)),
            "median_lwh": [round(float(v), 3) for v in med],
            "p10_lwh": [round(float(v), 3) for v in p10],
            "p90_lwh": [round(float(v), 3) for v in p90],
            "median_lidar_pts": med_pts,
        }
        print(
            f"{cls_name:<22} {len(arr):5d} "
            f"[{med[0]:4.2f},{med[1]:4.2f},{med[2]:4.2f}]     "
            f"[{p10[0]:4.2f},{p10[1]:4.2f},{p10[2]:4.2f}]     "
            f"[{p90[0]:4.2f},{p90[1]:4.2f},{p90[2]:4.2f}]     {med_pts:6d}"
        )

    out_path = out_dir / "mini_train_priors.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved priors -> {out_path}")
    return summary


def stage_cache(
    ds: NuScenesMini,
    cache_dir: Path,
    split: str = "all",
    max_samples_per_scene: Optional[int] = None,
) -> None:
    """Pre-compute & cache multi-model Det2D outputs for offline tuning."""
    tokens = ds.split_sample_tokens(split, max_samples_per_scene=max_samples_per_scene)
    detector = NuScenesDetector2D(PROJECT_ROOT)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    n_computed = 0
    for idx, tok in enumerate(tokens, start=1):
        img_paths = ds.image_paths(tok)
        all_cached = all((cache_dir / f"{tok}_{cam}.pkl").is_file() for cam in img_paths)
        if all_cached:
            if idx % 50 == 0 or idx == len(tokens):
                print(f"[cache] {idx}/{len(tokens)} (cached)", flush=True)
            continue
        smp = ds.load_sample(tok, load_images=True)
        detector.detect_sample(tok, smp.images, cache_dir=cache_dir)
        n_computed += 1
        elapsed = time.time() - t_start
        rate = elapsed / max(1, n_computed)
        rem_imgs = len(tokens) - idx
        if idx == 1 or idx % 10 == 0 or idx == len(tokens):
            print(
                f"[cache] {idx}/{len(tokens)} (ran={n_computed}, avg={rate:.2f}s/sample, "
                f"est_rem={rem_imgs * rate / 60:.1f}m)",
                flush=True,
            )


def _evaluate_pipeline_tokens(
    ds: NuScenesMini,
    tokens: List[str],
    cfg: NuScenesPipelineConfig,
    cache_dir: Path,
    detector: Optional[NuScenesDetector2D] = None,
    postprocess: bool = True,
    expert: Optional[VirtualExpert] = None,
) -> Dict[str, Any]:
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg, expert=expert)
    det = detector or NuScenesDetector2D(PROJECT_ROOT)
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    ordered_preds: Dict[int, List[Dict[str, Any]]] = {}
    ordered_calibs: Dict[int, Any] = {}
    fidx_of = {tok: i for i, tok in enumerate(tokens)}
    scene_frames = _scene_frames(ds, tokens)

    # One scene at a time: holding the point clouds of all val frames at once runs out of memory.
    for scene_tokens in scene_frames.values():
        items: List[Tuple[int, str, Any, Dict[str, Any]]] = []
        for tok in scene_tokens:
            img_paths = ds.image_paths(tok)
            all_cached = all((cache_dir / f"{tok}_{cam}.pkl").is_file() for cam in img_paths)
            smp = ds.load_sample(tok, load_images=(not all_cached))
            dets_by_cam = det.detect_sample(
                tok, smp.images, cache_dir=cache_dir, cameras=list(img_paths.keys())
            )
            gts_by_frame[tok] = ds.load_gt(tok)
            items.append((fidx_of[tok], tok, smp, dets_by_cam))
        seq_input = [(fidx, smp.points, smp.calib, dets) for fidx, _tok, smp, dets in items]
        seq_out = pipeline.process_sequence(seq_input, global_confidence_floor=0.0)
        if postprocess:
            # Same clean-up the CVAT adapter runs before writing the prelabels.
            seq_out = postprocess_sequence(seq_out)
        for fidx, tok, smp, _dets in items:
            p_dicts = _preds_to_eval_dicts(seq_out.get(fidx, []))
            preds_by_frame[tok] = p_dicts
            ordered_preds[fidx] = p_dicts
            ordered_calibs[fidx] = smp.calib

    metrics = evaluate_nuscenes(preds_by_frame, gts_by_frame)
    metrics["temporal_and_overlap"] = evaluate_temporal_and_overlap(ordered_preds, ordered_calibs)
    metrics["ready_boxes"] = evaluate_ready_boxes(preds_by_frame, gts_by_frame, scene_frames, check_ids=True)
    # Without the ID condition, to compare with the AutoExpert authors' results (they have no track ids).
    metrics["ready_boxes_no_id"] = evaluate_ready_boxes(preds_by_frame, gts_by_frame, scene_frames, check_ids=False)
    metrics["flip_parked"] = _parked_flips(metrics)
    # Record what was scored: val keeps only scenes whose files are present, which can change.
    metrics["scenes"] = sorted(scene_frames)
    return metrics


def _load_priors_into_cfg(cfg: NuScenesPipelineConfig, out_dir: Path) -> None:
    priors_path = out_dir / "mini_train_priors.json"
    if not priors_path.is_file():
        return
    data = json.loads(priors_path.read_text(encoding="utf-8"))
    for cls_name, info in data.items():
        if cls_name in cfg.class_priors and isinstance(info.get("median_lwh"), list):
            med = [float(v) for v in info["median_lwh"][:3]]
            cfg.class_priors[cls_name] = [round(v, 3) for v in med]


def _preload_cached_samples(
    ds: NuScenesMini, tokens: List[str], cache_dir: Path
) -> List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]:
    det = NuScenesDetector2D(PROJECT_ROOT)
    items = []
    for fidx, tok in enumerate(tokens):
        img_paths = ds.image_paths(tok)
        all_cached = all((cache_dir / f"{tok}_{cam}.pkl").is_file() for cam in img_paths)
        smp = ds.load_sample(tok, load_images=(not all_cached))
        dets_by_cam = det.detect_sample(
            tok, smp.images, cache_dir=cache_dir, cameras=list(img_paths.keys())
        )
        gts = ds.load_gt(tok)
        items.append((fidx, tok, smp, dets_by_cam, gts))
    return items


def _group_preloaded_scenes(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]
) -> List[List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]]:
    cur_scene: Optional[str] = None
    cur_items: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]] = []
    batches: List[List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]] = []
    for item in preloaded:
        sname = item[2].scene_name
        if sname != cur_scene:
            if cur_items:
                batches.append(cur_items)
            cur_scene = sname
            cur_items = []
        cur_items.append(item)
    if cur_items:
        batches.append(cur_items)
    return batches


def _eval_preloaded(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]],
    cfg: NuScenesPipelineConfig,
) -> Dict[str, Any]:
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    for items in _group_preloaded_scenes(preloaded):
        seq_input = [(fidx, smp.points, smp.calib, dets) for fidx, _tok, smp, dets, _gts in items]
        seq_out = pipeline.process_sequence(seq_input, global_confidence_floor=0.0)
        for fidx, tok, _smp, _dets, gts in items:
            preds_by_frame[tok] = _preds_to_eval_dicts(seq_out.get(fidx, []))
            gts_by_frame[tok] = gts
    return evaluate_nuscenes(preds_by_frame, gts_by_frame)


def _extract_surrogate_batches(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]],
    base_cfg: NuScenesPipelineConfig,
    floor_conf: float = 0.06,
) -> List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]]:
    low_cfg = copy.deepcopy(base_cfg)
    for k in list(low_cfg.conf_thresholds.keys()):
        low_cfg.conf_thresholds[k] = min(float(low_cfg.conf_thresholds[k]), floor_conf)
    low_cfg.monocular_min_conf = min(float(low_cfg.monocular_min_conf), 0.35)
    low_cfg.nms_bev_iou_same = max(float(low_cfg.nms_bev_iou_same), 0.30)
    low_cfg.nms_bev_ios_same = max(float(low_cfg.nms_bev_ios_same), 0.50)
    low_cfg.nms_bev_iou_cross = max(float(low_cfg.nms_bev_iou_cross), 0.30)
    low_cfg.nms_bev_ios_cross = max(float(low_cfg.nms_bev_ios_cross), 0.50)

    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=low_cfg)
    out_batches: List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]] = []
    for items in _group_preloaded_scenes(preloaded):
        batch = []
        for fidx, tok, smp, dets, gts in items:
            cands = pipeline.extract_frame_candidates(
                smp.points, smp.calib, dets, global_confidence_floor=0.0
            )
            batch.append((fidx, tok, smp.calib, cands, gts))
        out_batches.append(batch)
    return out_batches


def _eval_surrogate_batches(
    batches: List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]],
    cfg: NuScenesPipelineConfig,
) -> Dict[str, Any]:
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    tracker = NuScenesGlobalTracker(cfg)
    veh_set = {"car", "truck", "bus", "trailer", "construction_vehicle"}

    for items in batches:
        seq_records = []
        for fidx, tok, calib, cands, gts in items:
            filtered = []
            for c in cands:
                thr = float(cfg.conf_thresholds.get(c.cls_type, 0.20))
                if c.score2d < thr:
                    continue
                if c.is_monocular and (not cfg.enable_monocular_fallback or c.score2d < cfg.monocular_min_conf):
                    continue
                gate = cfg.reproj_iou_gate_vehicle if c.cls_type in veh_set else cfg.reproj_iou_gate_other
                if c.reproj_iou < gate:
                    continue
                filtered.append(c)
            kept, _ = apply_strict_non_overlap_nms(filtered, config=cfg)
            seq_records.append((fidx, calib, kept))
            gts_by_frame[tok] = gts

        seq_out = tracker.refine_sequence(seq_records)
        for fidx, tok, _calib, _cands, _gts in items:
            preds_by_frame[tok] = _preds_to_eval_dicts(seq_out.get(fidx, []))
    return evaluate_nuscenes(preds_by_frame, gts_by_frame)


def stage_tune(ds: NuScenesMini, out_dir: Path, cache_dir: Path) -> NuScenesPipelineConfig:
    """Tune geometry, per-class thresholds, and tracker/NMS strictly on ``mini_train``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "mini_train_priors.json").is_file():
        stage_priors(ds, out_dir)

    train_tokens = ds.split_sample_tokens("mini_train")
    print(f"Preloading {len(train_tokens)} mini_train samples + cached det2d ...", flush=True)
    preloaded = _preload_cached_samples(ds, train_tokens, cache_dir)
    geom_scenes = {"scene-0061", "scene-0553", "scene-0757", "scene-1094"}
    preloaded_geom = [it for it in preloaded if it[2].scene_name in geom_scenes]

    cfg = NuScenesPipelineConfig()
    _load_priors_into_cfg(cfg, out_dir)

    init_metrics = _eval_preloaded(preloaded, cfg)
    print(format_eval_table(init_metrics, title="Initial mini_train (323 frames before tuning)"))
    tune_log: List[Dict[str, Any]] = [
        {"step": "initial_323", "NDS_proxy": init_metrics["NDS_proxy"], "mAP": init_metrics["mAP"], "f1_2m": init_metrics["f1_2m"]}
    ]

    # Phase A: Geometry & clustering selection on 4 representative train scenes (161 consecutive frames)
    geom_best = _eval_preloaded(preloaded_geom, cfg)
    best_geom_nds = float(geom_best["NDS_proxy"])

    def _try_geom(label: str, mutators: List[Tuple[str, Any]]) -> None:
        nonlocal cfg, best_geom_nds, geom_best
        chosen = "keep"
        for desc, fn in mutators:
            trial = copy.deepcopy(cfg)
            fn(trial)
            m = _eval_preloaded(preloaded_geom, trial)
            nds = float(m["NDS_proxy"])
            if nds > best_geom_nds + 2e-4:
                best_geom_nds = nds
                geom_best = m
                cfg = trial
                chosen = desc
        tune_log.append({"step": label, "chosen": chosen, "geom_NDS_proxy": round(best_geom_nds, 4), "mAP": geom_best["mAP"]})
        print(f"[tune-geom:{label}] best={chosen} -> geom_NDS={best_geom_nds:.4f} mAP={geom_best['mAP']:.4f}", flush=True)

    _try_geom(
        "use_mask_classes",
        [
            ("all_seg", lambda c: setattr(c, "use_mask_classes", ["car", "truck", "bus", "pedestrian", "motorcycle", "bicycle"])),
            ("ped_only_mask", lambda c: setattr(c, "use_mask_classes", ["pedestrian", "motorcycle", "bicycle"])),
            ("no_masks", lambda c: setattr(c, "use_mask_classes", [])),
        ],
    )
    _try_geom(
        "dbscan_eps",
        [
            ("tight", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.55), setattr(c, "dbscan_eps_vru", 0.40), setattr(c, "dbscan_eps_small", 0.35))),
            ("medium", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.65), setattr(c, "dbscan_eps_vru", 0.45), setattr(c, "dbscan_eps_small", 0.40))),
            ("wide", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.80), setattr(c, "dbscan_eps_vru", 0.52), setattr(c, "dbscan_eps_small", 0.48))),
        ],
    )
    _try_geom(
        "reproj_gate",
        [
            ("relaxed", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.12), setattr(c, "reproj_iou_gate_other", 0.08), setattr(c, "min_cluster_pts_large", 3))),
            ("balanced", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.16), setattr(c, "reproj_iou_gate_other", 0.10), setattr(c, "min_cluster_pts_large", 4))),
            ("strict", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.22), setattr(c, "reproj_iou_gate_other", 0.14), setattr(c, "min_cluster_pts_large", 5))),
        ],
    )
    _try_geom(
        "barrier_split",
        [
            ("split_off", lambda c: setattr(c, "enable_barrier_split", False)),
            ("split_2.4_1.4", lambda c: (setattr(c, "enable_barrier_split", True), setattr(c, "barrier_split_len_m", 2.4), setattr(c, "barrier_seg_len_m", 1.4))),
            ("split_2.8_1.7", lambda c: (setattr(c, "enable_barrier_split", True), setattr(c, "barrier_split_len_m", 2.8), setattr(c, "barrier_seg_len_m", 1.7))),
        ],
    )

    # Phase B: Fast full-323-frame optimization over cached 3D candidates for conf thresholds, NMS & tracker
    print("Extracting full 323-frame permissive 3D candidate pool for Phase B tuning ...", flush=True)
    surrogate_batches = _extract_surrogate_batches(preloaded, cfg, floor_conf=0.06)
    sur_best = _eval_surrogate_batches(surrogate_batches, cfg)
    best_nds = float(sur_best["NDS_proxy"])

    def _try_surrogate(label: str, mutators: List[Tuple[str, Any]]) -> None:
        nonlocal cfg, best_nds, sur_best
        chosen = "keep"
        for desc, fn in mutators:
            trial = copy.deepcopy(cfg)
            fn(trial)
            m = _eval_surrogate_batches(surrogate_batches, trial)
            nds = float(m["NDS_proxy"])
            if nds > best_nds + 1e-4:
                best_nds = nds
                sur_best = m
                cfg = trial
                chosen = desc
        tune_log.append({"step": label, "chosen": chosen, "NDS_proxy": round(best_nds, 4), "mAP": sur_best["mAP"], "f1_2m": sur_best["f1_2m"]})
        print(f"[tune:{label}] best={chosen} -> NDS_proxy={best_nds:.4f} mAP={sur_best['mAP']:.4f} F1@2m={sur_best['f1_2m']:.4f}", flush=True)

    for round_idx in (1, 2):
        _try_surrogate(
            f"r{round_idx}_monocular_fallback",
            [
                ("mono_off", lambda c: setattr(c, "enable_monocular_fallback", False)),
                ("mono_0.40", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.40))),
                ("mono_0.50", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.50))),
                ("mono_0.60", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.60))),
            ],
        )
        for cls_name in NUSC_DET_CLASSES:
            if cls_name == "barrier":
                cand_vals = [0.06, 0.10, 0.14, 0.20, 0.28]
            elif cls_name in ("traffic_cone", "trailer", "construction_vehicle", "bicycle", "motorcycle"):
                cand_vals = [0.08, 0.14, 0.22, 0.30, 0.40]
            else:
                cand_vals = [0.12, 0.18, 0.25, 0.32, 0.40]
            _try_surrogate(
                f"r{round_idx}_conf_{cls_name}",
                [(f"{v:.2f}", (lambda v_: lambda c: c.conf_thresholds.__setitem__(cls_name, v_))(v)) for v in cand_vals],
            )
        _try_surrogate(
            f"r{round_idx}_nms_bev",
            [
                ("nms_strict", lambda c: (setattr(c, "nms_bev_iou_same", 0.05), setattr(c, "nms_bev_ios_same", 0.18), setattr(c, "nms_bev_iou_cross", 0.05), setattr(c, "nms_bev_ios_cross", 0.20))),
                ("nms_balanced", lambda c: (setattr(c, "nms_bev_iou_same", 0.08), setattr(c, "nms_bev_ios_same", 0.22), setattr(c, "nms_bev_iou_cross", 0.08), setattr(c, "nms_bev_ios_cross", 0.25))),
                ("nms_tight_0.15", lambda c: (setattr(c, "nms_bev_iou_same", 0.10), setattr(c, "nms_bev_ios_same", 0.28), setattr(c, "nms_bev_iou_cross", 0.10), setattr(c, "nms_bev_ios_cross", 0.30))),
            ],
        )
        _try_surrogate(
            f"r{round_idx}_seq_tracking",
            [
                ("static_0.6_gap1_sf0.38", lambda c: (setattr(c, "static_disp_thresh_m", 0.60), setattr(c, "gap_fill_max_frames", 1), setattr(c, "single_frame_min_conf", 0.38))),
                ("static_0.8_gap2_sf0.34", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 2), setattr(c, "single_frame_min_conf", 0.34))),
                ("static_0.8_gap2_sf0.28", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 2), setattr(c, "single_frame_min_conf", 0.28))),
                ("static_0.8_gap0_sf0.34", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 0), setattr(c, "single_frame_min_conf", 0.34))),
            ],
        )

    final_metrics = _eval_preloaded(preloaded, cfg)
    print(format_eval_table(final_metrics, title="Final Tuned mini_train (323 frames exact)"))
    tune_log.append({"step": "final_exact_323", "NDS_proxy": final_metrics["NDS_proxy"], "mAP": final_metrics["mAP"], "f1_2m": final_metrics["f1_2m"]})
    TUNED_CONFIG_PATH.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "tune_log.json").write_text(json.dumps(tune_log, indent=2), encoding="utf-8")
    print(f"Saved tuned config -> {TUNED_CONFIG_PATH}")
    return cfg


def _flip_line(stats: Dict[str, Any]) -> str:
    if not stats or not stats.get("tp"):
        return "n/a"
    static = (
        f", static {stats['static_flips']}/{stats['static_tp']}" if stats.get("static_tp") else ""
    )
    return f"{stats['flips']}/{stats['tp']} = {100 * stats['flip_rate']:.1f}%{static}"


def _eval_sets(ds: NuScenesMini) -> List[Tuple[str, List[str]]]:
    """The held-out sets to score: the default mini sets when their files exist, then val4 and val.

    On v1.0-trainval only val keyframes are downloaded, so scene-0061 (train) is skipped there.
    """
    sets: List[Tuple[str, List[str]]] = [("mini_val", ds.split_sample_tokens("mini_val"))]
    if "scene-0061" in ds.scenes_by_name and ds.scene_has_files("scene-0061"):
        sets.append(("scene0061_10f", ds.scene_sample_tokens("scene-0061", max_samples=10)))
        sets.append(("scene0061_full", ds.scene_sample_tokens("scene-0061")))
    sets.append(("val4", ds.split_sample_tokens("val4")))
    val_tokens = ds.split_sample_tokens("val")
    if len(val_tokens) > len(sets[-1][1]):  # more than the val4 scenes: real val data is present
        sets.append(("val", val_tokens))
    return [(tag, toks) for tag, toks in sets if toks]


VEHICLE_CLASSES: Tuple[str, ...] = ("car", "truck", "bus", "trailer", "construction_vehicle", "emergency_vehicle")


def _parked_flips(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """180-degree flips among matched static (parked) vehicles, summed over the vehicle classes present."""
    flips = tp = 0
    for cls in VEHICLE_CLASSES:
        stats = (metrics["per_class"].get(cls) or {}).get("flip") or {}
        flips += int(stats.get("static_flips", 0))
        tp += int(stats.get("static_tp", 0))
    return {"flips": flips, "tp": tp, "flip_rate": round(flips / tp, 4) if tp else None}


def _scene_frames(ds: NuScenesMini, tokens: List[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for tok in tokens:
        out.setdefault(ds.scenes_by_tok[ds.samples_by_tok[tok]["scene_token"]]["name"], []).append(tok)
    return out


def _evaluate_author(ds: NuScenesMini, tokens: List[str], path: Path) -> Dict[str, Any]:
    """Score the AutoExpert authors' 3D results on ``tokens``: 18 classes, folded to 10, ready boxes."""
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    if set(results) != set(tokens):
        raise ValueError(f"{path}: {len(results)} samples, expected the {len(tokens)} samples of this set")
    gts18 = {t: ds.load_gt(t, NUSC_CATEGORY_TO_LT3D) for t in tokens}
    gts10 = {t: ds.load_gt(t) for t in tokens}
    all18 = author_preds(ds, results, 0.0)
    out: Dict[str, Any] = {
        "lt3d_18": evaluate_nuscenes(
            all18, gts18, LT3D_CLASSES, LT3D_CLASS_RANGE_M, LT3D_MIN_PRECISION, LT3D_MIN_RECALL, devkit_interp=True
        ),
        # The paper's numbers use min precision / recall 0.1 (checked on all of val: MHT 0.192 vs 0.191 here).
        "paper_18": evaluate_nuscenes(all18, gts18, LT3D_CLASSES, LT3D_CLASS_RANGE_M, devkit_interp=True),
        "det_10": evaluate_nuscenes(author_preds(ds, results, 0.0, LT3D_TO_DET), gts10),
    }
    for key in ("lt3d_18", "det_10"):
        out[key]["flip_parked"] = _parked_flips(out[key])
    frames = _scene_frames(ds, tokens)
    out["ready_18"] = evaluate_ready_boxes(
        author_preds(ds, results, AUTHOR_SCORE_THRESHOLD), gts18, frames, check_ids=False,
        classes=LT3D_CLASSES, class_range=LT3D_CLASS_RANGE_M,
    )
    out["ready_10"] = evaluate_ready_boxes(
        author_preds(ds, results, AUTHOR_SCORE_THRESHOLD, LT3D_TO_DET), gts10, frames, check_ids=False
    )
    return out


def _baseline_row(name: str, m: Dict[str, Any], ready: Dict[str, Any]) -> str:
    vru = m.get("flip_vru") or {}
    parked = m.get("flip_parked") or {}
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    return (
        f"  {name:<24} mAP={m['mAP']:.4f} mAOE={m['mAOE']:.3f} mASE={m['mASE']:.3f} "
        f"flip VRU={pct(vru.get('flip_rate'))} parked={pct(parked.get('flip_rate'))} | {_ready_line(ready)}"
    )


def _ready_line(r: Dict[str, Any]) -> str:
    if not r.get("gt_total"):
        return "n/a"
    return (
        f"ready {100 * r['ready_rate']:.1f}% | fix {100 * r['fix_rate']:.1f}% | "
        f"missing {100 * r['missing_rate']:.1f}% of {r['gt_total']} GT | extra {r['extra_per_frame']}/frame | "
        f"fails {r['fail_reasons']} | id_checked={r['id_checked']}"
    )


def _image_loader(ds: NuScenesMini):
    """Camera image of a sample for the virtual expert; a missing or unreadable file fails loudly."""

    def load(sample_token: str, camera: str) -> np.ndarray:
        path = ds.image_paths(sample_token).get(camera)
        image = cv2.imread(str(path)) if path is not None else None
        if image is None:
            raise FileNotFoundError(f"Sample {sample_token}: no readable {camera} image ({path})")
        return image

    return load


def stage_eval(
    ds: NuScenesMini,
    out_dir: Path,
    cache_dir: Path,
    vru_heading_mode: str = "full",
    author_dir: Optional[Path] = None,
    vlm_mode: str = "off",
    expert_mode: str = "cache_only",
    only_sets: Optional[List[str]] = None,
) -> None:
    """Evaluate tuned pipeline on held-out ``mini_val`` and ``scene-0061`` (10f & full).

    With ``vru_heading_mode="simplified"`` results are saved with a ``_simplified`` suffix and,
    when the ``full`` results exist, the pedestrian / two-wheeler flip rates are compared.
    With ``author_dir`` (holding ``3D_results_<set>.json`` from ``autoexpert_filter_results.py``), the
    AutoExpert authors' results are scored next to the engine on ``val4`` and ``val``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_tuned_config()
    cfg.vru_heading_mode = vru_heading_mode
    cfg.vlm_mode = vlm_mode
    suffix = "" if vru_heading_mode == "full" else f"_{vru_heading_mode}"
    det = NuScenesDetector2D(PROJECT_ROOT)
    expert = make_expert(vlm_mode, expert_mode, _image_loader(ds))
    if expert is not None:
        suffix += f"_vlm-{vlm_mode}"

    sets = [(tag, toks) for tag, toks in _eval_sets(ds) if not only_sets or tag in only_sets]
    if not sets:
        raise SystemExit(f"No eval set named {only_sets} has data")
    for tag, tokens in sets:
        if expert is not None:
            expert.stats.clear()  # per set; `pending` keeps growing: it is the batch to send
        metrics = _evaluate_pipeline_tokens(ds, tokens, cfg, cache_dir, detector=det, expert=expert)
        if expert is not None:
            metrics["vlm"] = {"mode": vlm_mode, "expert_mode": expert_mode, "stats": dict(expert.stats),
                              "pending": len(expert.pending)}
            print(f"VLM [{tag}]: {metrics['vlm']}")
        print(format_eval_table(metrics, title=f"Tuned Pipeline ({tag}, VRU heading: {vru_heading_mode})"))
        print(f"Temporal & overlap [{tag}]: {metrics.get('temporal_and_overlap', {})}")
        print(f"Ready boxes [{tag}]: {_ready_line(metrics['ready_boxes'])}")
        (out_dir / f"tuned_{tag}{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        if author_dir is not None and tag in ("val4", "val"):
            author = _evaluate_author(ds, tokens, author_dir / f"3D_results_{tag}.json")
            (out_dir / f"autoexpert_{tag}.json").write_text(json.dumps(author, indent=2), encoding="utf-8")
            print(f"Baseline [{tag}] ({len(metrics['scenes'])} scenes; authors: score >= 0 for mAP, "
                  f">= {AUTHOR_SCORE_THRESHOLD} for ready boxes, no ID check):")
            print(_baseline_row("engine (10 cls, ID)", metrics, metrics["ready_boxes"]))
            print(_baseline_row("engine (10 cls, no ID)", metrics, metrics["ready_boxes_no_id"]))
            print(_baseline_row("authors (18 cls, LT3D)", author["lt3d_18"], author["ready_18"]))
            print(f"  {'authors (18 cls, paper)':<24} mAP={author['paper_18']['mAP']:.4f}")
            print(_baseline_row("authors -> 10 cls", author["det_10"], author["ready_10"]))

        full_path = out_dir / f"tuned_{tag}.json"
        if vru_heading_mode != "full" and full_path.is_file():
            full = json.loads(full_path.read_text(encoding="utf-8"))
            print(f"180-deg flips, pedestrian + 2-wheelers [{tag}]:")
            print(f"  full       : {_flip_line(full.get('flip_vru', {}))}")
            print(f"  {vru_heading_mode:<11}: {_flip_line(metrics.get('flip_vru', {}))}")

        # baseline_<tag>.json: metrics of the retired per-camera Dual-Branch engine, kept from older runs.
        base_path = out_dir / f"baseline_{tag}.json"
        if base_path.is_file():
            base = json.loads(base_path.read_text(encoding="utf-8"))
            print(
                f"Comparison [{tag}]: NDS_proxy {base['NDS_proxy']:.4f} -> {metrics['NDS_proxy']:.4f} "
                f"(Δ={metrics['NDS_proxy'] - base['NDS_proxy']:+.4f}) | "
                f"mAP {base['mAP']:.4f} -> {metrics['mAP']:.4f} | "
                f"F1@2m {base['f1_2m']:.4f} -> {metrics['f1_2m']:.4f}"
            )

    if expert is not None and expert.pending:
        # Requests the cache could not answer, for the Batch API (GĐ2-07); rerun with cache_only afterwards.
        PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PENDING_PATH.open("w", encoding="utf-8") as fh:
            for key, params in expert.pending.items():
                fh.write(json.dumps({"key": key, "params": params}) + "\n")
        print(f"VLM: {len(expert.pending)} requests to send -> {PENDING_PATH}")

def main() -> int:
    parser = argparse.ArgumentParser(description="nuScenes offline GT priors, cache, tuning & eval.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["priors", "cache", "tune", "eval"],
    )
    parser.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--split", default="all")
    parser.add_argument("--max-samples-per-scene", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--vru-heading-mode",
        choices=["full", "simplified"],
        default="full",
        help="eval stage: pedestrian / cyclist heading from the full pose fitter or the simplified one",
    )
    parser.add_argument(
        "--author-dir",
        type=Path,
        default=None,
        help="eval stage: folder with the AutoExpert authors' 3D_results_<set>.json, scored on val4 and val",
    )
    parser.add_argument(
        "--vlm-mode", choices=list(VLM_MODES), default="off",
        help="eval stage: virtual expert for car / truck / bus heading (and hidden size with direction_size)",
    )
    parser.add_argument(
        "--expert-mode", choices=list(EXPERT_MODES), default="cache_only",
        help="eval stage: live calls the paid Gemini API; collect queues misses for the Batch API; "
             "cache_only (default) never calls",
    )
    parser.add_argument("--sets", nargs="+", default=None, help="eval stage: only these sets (e.g. val4)")
    args = parser.parse_args()

    ds = NuScenesMini(dataroot=args.dataroot, version=args.version)
    if args.stage == "priors":
        stage_priors(ds, args.out_dir)
    elif args.stage == "cache":
        stage_cache(ds, args.cache_dir, split=args.split, max_samples_per_scene=args.max_samples_per_scene)
    elif args.stage == "tune":
        stage_tune(ds, args.out_dir, args.cache_dir)
    elif args.stage == "eval":
        stage_eval(ds, args.out_dir, args.cache_dir, vru_heading_mode=args.vru_heading_mode, author_dir=args.author_dir,
                   vlm_mode=args.vlm_mode, expert_mode=args.expert_mode, only_sets=args.sets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
