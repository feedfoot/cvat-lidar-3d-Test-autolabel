"""Keep the AutoExpert authors' 3D results (nuScenes submission JSON) for one evaluation split.

The authors' file covers nuScenes val in the global frame, 18 LT3D classes, no track ids. This keeps the
samples of the split's scenes (`val4` or `val`), lists scenes with no results and fails on a scene with only
part of its keyframes, since a partial scene would skew the per-scene ready-box metric. It reads only
scene.json and sample.json: loading the whole trainval metadata takes ~6 GB of RAM.

    python scripts/autoexpert_filter_results.py --dataroot D:/nuscenes \
        --results D:/autoexpert/raw/3D_results.json --split val4 --out D:/autoexpert/3D_results_val4.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.nuscenes_dataset import VAL4_SCENES, VAL_SCENES  # noqa: E402

SPLITS = {"val": VAL_SCENES, "val4": VAL4_SCENES}


def filter_results(
    results: Dict[str, List[Dict[str, Any]]],
    scene_tokens: Dict[str, List[str]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """Return (results of fully covered scenes, scenes with no results). Raise on a partly covered scene."""
    kept: Dict[str, List[Dict[str, Any]]] = {}
    without: List[str] = []
    for scene, tokens in scene_tokens.items():
        present = [t for t in tokens if t in results]
        if not present:
            without.append(scene)
            continue
        if len(present) != len(tokens):
            missing = [t for t in tokens if t not in results]
            raise ValueError(
                f"{scene}: results for {len(present)}/{len(tokens)} keyframes, missing e.g. {missing[:3]}"
            )
        kept.update({t: results[t] for t in tokens})
    return kept, without


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    meta = args.dataroot / args.version
    load = lambda name: json.loads((meta / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    scene_by_token = {s["token"]: s["name"] for s in load("scene")}
    scenes = SPLITS[args.split]
    unknown = sorted(set(scenes) - set(scene_by_token.values()))
    if unknown:
        raise ValueError(f"Scenes not in {meta}: {unknown[:5]}")
    scene_tokens: Dict[str, List[str]] = {s: [] for s in scenes}
    for smp in load("sample"):
        name = scene_by_token[smp["scene_token"]]
        if name in scene_tokens:
            scene_tokens[name].append(smp["token"])

    data = json.loads(args.results.read_text(encoding="utf-8"))
    if "results" not in data:
        raise ValueError(f"{args.results}: no 'results' key, not a nuScenes submission file")
    kept, without = filter_results(data["results"], scene_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": data.get("meta", {}), "results": kept}), encoding="utf-8")
    n_boxes = sum(len(v) for v in kept.values())
    print(
        f"[{args.split}] {len(scenes) - len(without)}/{len(scenes)} scenes with results, "
        f"{len(kept)} samples, {n_boxes} boxes -> {args.out}"
    )
    if without:
        print(f"[{args.split}] scenes without results: {without}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
