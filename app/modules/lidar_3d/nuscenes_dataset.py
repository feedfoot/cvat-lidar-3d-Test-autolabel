"""Pure-Python/NumPy reader for nuScenes mini keyframes and annotations.

Loads nuScenes JSON metadata tables and keyframe sensor files without requiring
``nuscenes-devkit`` or ``pyquaternion``. GT annotation reading lives in
``load_gt()`` strictly for offline analysis, tuning, and evaluation; inference
pipelines must only consume ``load_sample()``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_CATEGORY_TO_DET,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    make_T,
    quat_to_rot,
    wrap_angle,
)

MINI_TRAIN_SCENES: List[str] = [
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
]

MINI_VAL_SCENES: List[str] = [
    "scene-0103",
    "scene-0916",
]

# nuScenes v1.0-trainval val split (150 scenes), copied from nuscenes-devkit utils/splits.py.
VAL_SCENES: List[str] = [
    "scene-0003", "scene-0012", "scene-0013", "scene-0014", "scene-0015", "scene-0016",
    "scene-0017", "scene-0018", "scene-0035", "scene-0036", "scene-0038", "scene-0039",
    "scene-0092", "scene-0093", "scene-0094", "scene-0095", "scene-0096", "scene-0097",
    "scene-0098", "scene-0099", "scene-0100", "scene-0101", "scene-0102", "scene-0103",
    "scene-0104", "scene-0105", "scene-0106", "scene-0107", "scene-0108", "scene-0109",
    "scene-0110", "scene-0221", "scene-0268", "scene-0269", "scene-0270", "scene-0271",
    "scene-0272", "scene-0273", "scene-0274", "scene-0275", "scene-0276", "scene-0277",
    "scene-0278", "scene-0329", "scene-0330", "scene-0331", "scene-0332", "scene-0344",
    "scene-0345", "scene-0346", "scene-0519", "scene-0520", "scene-0521", "scene-0522",
    "scene-0523", "scene-0524", "scene-0552", "scene-0553", "scene-0554", "scene-0555",
    "scene-0556", "scene-0557", "scene-0558", "scene-0559", "scene-0560", "scene-0561",
    "scene-0562", "scene-0563", "scene-0564", "scene-0565", "scene-0625", "scene-0626",
    "scene-0627", "scene-0629", "scene-0630", "scene-0632", "scene-0633", "scene-0634",
    "scene-0635", "scene-0636", "scene-0637", "scene-0638", "scene-0770", "scene-0771",
    "scene-0775", "scene-0777", "scene-0778", "scene-0780", "scene-0781", "scene-0782",
    "scene-0783", "scene-0784", "scene-0794", "scene-0795", "scene-0796", "scene-0797",
    "scene-0798", "scene-0799", "scene-0800", "scene-0802", "scene-0904", "scene-0905",
    "scene-0906", "scene-0907", "scene-0908", "scene-0909", "scene-0910", "scene-0911",
    "scene-0912", "scene-0913", "scene-0914", "scene-0915", "scene-0916", "scene-0917",
    "scene-0919", "scene-0920", "scene-0921", "scene-0922", "scene-0923", "scene-0924",
    "scene-0925", "scene-0926", "scene-0927", "scene-0928", "scene-0929", "scene-0930",
    "scene-0931", "scene-0962", "scene-0963", "scene-0966", "scene-0967", "scene-0968",
    "scene-0969", "scene-0971", "scene-0972", "scene-1059", "scene-1060", "scene-1061",
    "scene-1062", "scene-1063", "scene-1064", "scene-1065", "scene-1066", "scene-1067",
    "scene-1068", "scene-1069", "scene-1070", "scene-1071", "scene-1072", "scene-1073",
]

# The v1.0-mini scenes that belong to val: the fast set for quick checks.
VAL4_SCENES: List[str] = ["scene-0103", "scene-0553", "scene-0796", "scene-0916"]


@dataclass
class NuScenesSampleInput:
    """Sensor-only inputs for a single nuScenes keyframe in LIDAR_TOP frame."""

    sample_token: str
    scene_name: str
    timestamp: int
    location: str
    points: np.ndarray  # (N, 4) float32 [x, y, z, intensity]
    calib: NuScenesFrameCalib
    images: Dict[str, np.ndarray]  # BGR images keyed by CAM_*


def resolve_nuscenes_dataroot(dataroot: Path | str, version: str = "v1.0-mini") -> Path:
    """Resolve the directory directly containing ``<version>/`` and ``samples/``."""
    root = Path(dataroot).expanduser().resolve()
    if (root / version).is_dir():
        return root
    nested = root / "nuscenes"
    if (nested / version).is_dir():
        return nested
    raise FileNotFoundError(f"Could not find nuScenes metadata folder {version!r} under {root}.")


def global_box_to_lidar(
    T_global_to_lidar: np.ndarray, translation: List[float], rotation: List[float], size: List[float]
) -> List[float]:
    """nuScenes global box (centre, quaternion wxyz, size [w, l, h]) -> LIDAR_TOP ``[cx, cy, cz, l, w, h, yaw]``."""
    center_l = (T_global_to_lidar @ np.array([*translation[:3], 1.0], dtype=np.float64))[:3]
    x_axis_l = T_global_to_lidar[:3, :3] @ quat_to_rot(rotation) @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yaw_l = wrap_angle(math.atan2(float(x_axis_l[1]), float(x_axis_l[0])))
    w_n, l_n, h_n = [float(v) for v in size[:3]]
    return [round(float(v), 4) for v in (*center_l, l_n, w_n, h_n, yaw_l)]


def _load_table(meta_dir: Path, name: str) -> List[Dict[str, Any]]:
    path = meta_dir / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing nuScenes metadata table: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class NuScenesMini:
    """Lightweight nuScenes dataset reader backed purely by JSON tables + NumPy."""

    def __init__(self, dataroot: Path | str, version: str = "v1.0-mini") -> None:
        self.root = resolve_nuscenes_dataroot(dataroot, version)
        self.version = version
        self.meta_dir = self.root / version

        self.scenes: List[Dict[str, Any]] = _load_table(self.meta_dir, "scene")
        self.scenes_by_name: Dict[str, Dict[str, Any]] = {s["name"]: s for s in self.scenes}
        self.scenes_by_tok: Dict[str, Dict[str, Any]] = {s["token"]: s for s in self.scenes}
        self.samples_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "sample")
        }
        self.logs_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "log")
        }
        self.cs_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "calibrated_sensor")
        }
        self.ep_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "ego_pose")
        }
        self.sensor_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "sensor")
        }
        self.inst_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "instance")
        }
        self.cat_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "category")
        }

        self.sd_by_sample_chan: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for sd in _load_table(self.meta_dir, "sample_data"):
            if not sd.get("is_key_frame", False):
                continue
            cs = self.cs_by_tok.get(sd["calibrated_sensor_token"], {})
            sensor = self.sensor_by_tok.get(cs.get("sensor_token", ""), {})
            chan = str(sensor.get("channel") or "")
            if chan:
                self.sd_by_sample_chan[(sd["sample_token"], chan)] = sd

        self.anns_by_sample: Dict[str, List[Dict[str, Any]]] = {}
        self.ann_by_tok: Dict[str, Dict[str, Any]] = {}
        for ann in _load_table(self.meta_dir, "sample_annotation"):
            self.anns_by_sample.setdefault(ann["sample_token"], []).append(ann)
            self.ann_by_tok[ann["token"]] = ann

    def scene_names(self) -> List[str]:
        return [s["name"] for s in self.scenes]

    def scene_sample_tokens(self, scene_name: str, max_samples: Optional[int] = None) -> List[str]:
        scene_rec = self.scenes_by_name.get(scene_name)
        if scene_rec is None:
            raise ValueError(f"Scene {scene_name!r} not found. Available: {self.scene_names()}")
        tokens: List[str] = []
        cur_tok = str(scene_rec.get("first_sample_token") or "")
        while cur_tok:
            smp = self.samples_by_tok.get(cur_tok)
            if smp is None:
                break
            tokens.append(cur_tok)
            if max_samples is not None and len(tokens) >= max_samples:
                break
            cur_tok = str(smp.get("next") or "")
        return tokens

    def scene_has_files(self, scene_name: str) -> bool:
        """True when every keyframe of the scene has its LIDAR_TOP and six camera files on disk."""
        for tok in self.scene_sample_tokens(scene_name):
            for chan in ("LIDAR_TOP", *NUSC_CAMERAS):
                sd = self.sd_by_sample_chan.get((tok, chan))
                if sd is None or not (self.root / sd["filename"]).is_file():
                    return False
        return True

    def complete_scenes(self, scene_names: List[str], label: str = "") -> List[str]:
        """Scenes of the list present in the metadata with all keyframe files; prints the counts."""
        present = [s for s in scene_names if s in self.scenes_by_name]
        complete = [s for s in present if self.scene_has_files(s)]
        print(
            f"[split {label or 'scenes'}] {len(complete)}/{len(scene_names)} scenes complete, "
            f"{len(present) - len(complete)} missing files, {len(scene_names) - len(present)} not in {self.version}",
            flush=True,
        )
        return complete

    def split_sample_tokens(
        self,
        split: str = "mini_train",
        max_samples_per_scene: Optional[int] = None,
    ) -> List[str]:
        if split == "mini_train":
            scenes = [s for s in MINI_TRAIN_SCENES if s in self.scenes_by_name]
        elif split == "mini_val":
            scenes = [s for s in MINI_VAL_SCENES if s in self.scenes_by_name]
        elif split in ("val", "val4"):
            scenes = self.complete_scenes(VAL_SCENES if split == "val" else VAL4_SCENES, label=split)
        elif split == "all":
            scenes = self.scene_names()
        elif split in self.scenes_by_name:
            scenes = [split]
        else:
            raise ValueError(f"Unknown nuScenes split or scene: {split!r}")

        out: List[str] = []
        for sname in scenes:
            out.extend(self.scene_sample_tokens(sname, max_samples=max_samples_per_scene))
        return out

    def sample_meta(self, sample_token: str) -> Dict[str, Any]:
        smp = self.samples_by_tok[sample_token]
        scene_rec = self.scenes_by_tok.get(smp["scene_token"], {})
        log_rec = self.logs_by_tok.get(scene_rec.get("log_token", ""), {})
        return {
            "sample_token": sample_token,
            "scene_name": str(scene_rec.get("name", "")),
            "timestamp": int(smp.get("timestamp", 0)),
            "location": str(log_rec.get("location", "")),
        }

    def lidar_path(self, sample_token: str) -> Path:
        sd_lidar = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if sd_lidar is None:
            raise RuntimeError(f"Sample {sample_token} missing LIDAR_TOP keyframe.")
        return self.root / sd_lidar["filename"]

    def image_paths(self, sample_token: str) -> Dict[str, Path]:
        paths: Dict[str, Path] = {}
        for cam_name in NUSC_CAMERAS:
            sd_cam = self.sd_by_sample_chan.get((sample_token, cam_name))
            if sd_cam is None:
                continue
            img_path = self.root / sd_cam["filename"]
            if img_path.is_file():
                paths[cam_name] = img_path
        return paths

    def _lidar_transforms(self, sample_token: str) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float]]:
        sd_lidar = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if sd_lidar is None:
            raise RuntimeError(f"Sample {sample_token} missing LIDAR_TOP keyframe.")
        cs_lidar = self.cs_by_tok[sd_lidar["calibrated_sensor_token"]]
        ep_lidar = self.ep_by_tok[sd_lidar["ego_pose_token"]]
        T_lidar_to_ego = make_T(quat_to_rot(cs_lidar["rotation"]), cs_lidar["translation"])
        T_ego_l_to_global = make_T(quat_to_rot(ep_lidar["rotation"]), ep_lidar["translation"])
        T_lidar_to_global = T_ego_l_to_global @ T_lidar_to_ego
        # In nuScenes ego coordinates +X is ego forward -> transform back into LIDAR_TOP frame.
        fwd_lidar = T_lidar_to_ego[:3, :3].T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        norm = math.hypot(float(fwd_lidar[0]), float(fwd_lidar[1]))
        ego_fwd_xy = (
            (float(fwd_lidar[0]) / norm, float(fwd_lidar[1]) / norm) if norm > 1e-6 else (0.0, 1.0)
        )
        lidar_height = float(cs_lidar["translation"][2])
        return T_lidar_to_ego, T_lidar_to_global, lidar_height, ego_fwd_xy

    def build_frame_calib(self, sample_token: str) -> NuScenesFrameCalib:
        meta = self.sample_meta(sample_token)
        _T_l2e, T_lidar_to_global, lidar_height, ego_fwd_xy = self._lidar_transforms(sample_token)

        cameras: Dict[str, NuScenesCameraCalib] = {}
        for cam_name in NUSC_CAMERAS:
            sd_cam = self.sd_by_sample_chan.get((sample_token, cam_name))
            if sd_cam is None:
                continue
            img_path = self.root / sd_cam["filename"]
            if not img_path.is_file():
                continue
            cs_cam = self.cs_by_tok[sd_cam["calibrated_sensor_token"]]
            ep_cam = self.ep_by_tok[sd_cam["ego_pose_token"]]
            T_cam_to_ego = make_T(quat_to_rot(cs_cam["rotation"]), cs_cam["translation"])
            T_ego_c_to_global = make_T(quat_to_rot(ep_cam["rotation"]), ep_cam["translation"])
            T_lidar_to_cam = (
                np.linalg.inv(T_cam_to_ego) @ np.linalg.inv(T_ego_c_to_global) @ T_lidar_to_global
            )
            K = np.asarray(cs_cam["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
            cameras[cam_name] = NuScenesCameraCalib(
                name=cam_name,
                K=K,
                T_lidar_to_cam=T_lidar_to_cam,
                width=int(sd_cam.get("width") or 1600),
                height=int(sd_cam.get("height") or 900),
            )

        return NuScenesFrameCalib(
            lidar_height=lidar_height,
            cameras=cameras,
            sample_token=sample_token,
            T_lidar_to_global=T_lidar_to_global,
            ego_forward_xy=ego_fwd_xy,
            location=meta["location"],
            timestamp=meta["timestamp"],
        )

    def load_sample(self, sample_token: str, *, load_images: bool = True) -> NuScenesSampleInput:
        meta = self.sample_meta(sample_token)
        bin_path = self.lidar_path(sample_token)
        points = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 5)[:, :4].copy()
        calib = self.build_frame_calib(sample_token)

        images: Dict[str, np.ndarray] = {}
        if load_images:
            for cam_name, img_path in self.image_paths(sample_token).items():
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    images[cam_name] = img

        return NuScenesSampleInput(
            sample_token=sample_token,
            scene_name=meta["scene_name"],
            timestamp=meta["timestamp"],
            location=meta["location"],
            points=points,
            calib=calib,
            images=images,
        )

    def _ann_velocity(self, ann: Dict[str, Any]) -> Optional[List[float]]:
        """Global-frame XY velocity (m/s) from the previous/next annotation, as the nuScenes devkit does."""
        prev = self.ann_by_tok.get(ann.get("prev") or "")
        nxt = self.ann_by_tok.get(ann.get("next") or "")
        first = prev or ann
        last = nxt or ann
        if first is last:
            return None
        t0 = self.samples_by_tok.get(first["sample_token"], {}).get("timestamp")
        t1 = self.samples_by_tok.get(last["sample_token"], {}).get("timestamp")
        if t0 is None or t1 is None:
            return None
        dt = (float(t1) - float(t0)) * 1e-6
        if dt <= 0.0:
            return None
        if prev is not None and nxt is not None and dt > 3.0:
            # Same cap as the devkit: very long gaps make the estimate meaningless.
            return None
        dx = float(last["translation"][0]) - float(first["translation"][0])
        dy = float(last["translation"][1]) - float(first["translation"][1])
        return [round(dx / dt, 4), round(dy / dt, 4)]

    def global_to_lidar(self, sample_token: str) -> np.ndarray:
        """4x4 transform from the global frame to this sample's LIDAR_TOP frame."""
        return np.linalg.inv(self._lidar_transforms(sample_token)[1])

    def load_gt(
        self, sample_token: str, category_map: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """Offline-only helper converting GT boxes to LIDAR_TOP ``[cx, cy, cz, l, w, h, yaw]``.

        ``category_map`` maps nuScenes categories to eval classes (default: the 10 detection
        classes; ``NUSC_CATEGORY_TO_LT3D`` for the 18 LT3D classes). Unmapped categories are skipped.
        """
        cat_map = NUSC_CATEGORY_TO_DET if category_map is None else category_map
        T_global_to_lidar = self.global_to_lidar(sample_token)

        gt_objs: List[Dict[str, Any]] = []
        for ann in self.anns_by_sample.get(sample_token, []):
            inst = self.inst_by_tok.get(ann["instance_token"])
            if inst is None:
                continue
            cat = self.cat_by_tok.get(inst["category_token"])
            if cat is None:
                continue
            det_cls = cat_map.get(cat["name"])
            if det_cls is None:
                continue

            gt_objs.append(
                {
                    "category": det_cls,
                    "raw_category": cat["name"],
                    "box": global_box_to_lidar(T_global_to_lidar, ann["translation"], ann["rotation"], ann["size"]),
                    "num_lidar_pts": int(ann.get("num_lidar_pts", 0)),
                    "num_radar_pts": int(ann.get("num_radar_pts", 0)),
                    "instance_token": str(ann.get("instance_token", "")),
                    "visibility_token": str(ann.get("visibility_token", "")),
                    "velocity": self._ann_velocity(ann),
                }
            )
        return gt_objs
