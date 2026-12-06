"""Fetch nuScenes v1.0-trainval metadata and only the val keyframes (LIDAR_TOP + 6 cameras).

The trainval sensor blobs are ~293 GB in 10 archives and the val scenes are spread over all of them.
This script downloads one archive at a time next to the dataroot (curl, resumable), writes only the
keyframe files of the 150 val scenes (~13 GB kept) and deletes the archive. Peak extra disk is one
archive (39 GB at most). Each finished part leaves a marker, so a rerun resumes.

    python scripts/nuscenes_fetch_val_keyframes.py --dataroot D:/nuscenes
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Iterable, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.nuscenes_dataset import VAL_SCENES  # noqa: E402
from app.modules.lidar_3d.nuscenes_profile import NUSC_CAMERAS  # noqa: E402

BASE_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
VERSION = "v1.0-trainval"
PARTS = range(1, 11)
MAX_ATTEMPTS = 5
CHANNELS = {"LIDAR_TOP", *NUSC_CAMERAS}


def _safe_target(dataroot: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe path in archive: {name}")
    return dataroot.joinpath(*rel.parts)


def _download(url: str, dest: Path) -> None:
    """Download with curl, resuming after the connection resets this CDN often sends."""
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = subprocess.run(
            [curl, "-fL", "-sS", "-C", "-", "--retry", "50", "--retry-all-errors", "--retry-delay", "10",
             "-o", str(dest), url],
            check=False,
        )
        if result.returncode == 0:
            return
        print(f"[download] curl exit {result.returncode} (attempt {attempt}) for {url}", flush=True)
        time.sleep(30 * attempt)
    raise RuntimeError(f"Download failed after {MAX_ATTEMPTS} attempts: {url}")


def _extract(url: str, dataroot: Path, wanted: Set[str] | None) -> int:
    """Download a .tgz next to dataroot, write members (all, or only `wanted`), delete it. Returns files written."""
    archive = dataroot.parent / (dataroot.name + "-" + url.rsplit("/", 1)[-1])
    _download(url, archive)
    written = 0
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or (wanted is not None and member.name not in wanted):
                continue
            target = _safe_target(dataroot, member.name)
            if target.exists() and target.stat().st_size == member.size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with tar.extractfile(member) as src, open(tmp, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            tmp.replace(target)
            written += 1
    archive.unlink()
    return written


def _with_retries(label: str, fn) -> int:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:  # network resets are common on 30 GB streams
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 30 * attempt
            print(f"[{label}] attempt {attempt} failed: {exc!r}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def val_keyframe_files(meta_dir: Path, val_scenes: Iterable[str]) -> Set[str]:
    """Filenames (archive paths) of LIDAR_TOP and camera keyframes of the given scenes."""
    load = lambda name: json.loads((meta_dir / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    names = set(val_scenes)
    scene_tokens = {s["token"] for s in load("scene") if s["name"] in names}
    missing = names - {s["name"] for s in load("scene")}
    if missing:
        raise ValueError(f"Val scenes missing from {meta_dir}: {sorted(missing)[:5]}")
    sample_tokens = {s["token"] for s in load("sample") if s["scene_token"] in scene_tokens}
    sensor_channel = {c["token"]: c["channel"] for c in load("sensor")}
    calib_channel = {c["token"]: sensor_channel[c["sensor_token"]] for c in load("calibrated_sensor")}
    return {
        sd["filename"]
        for sd in load("sample_data")
        if sd["is_key_frame"]
        and sd["sample_token"] in sample_tokens
        and calib_channel[sd["calibrated_sensor_token"]] in CHANNELS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataroot", type=Path, required=True)
    args = parser.parse_args()
    dataroot: Path = args.dataroot
    dataroot.mkdir(parents=True, exist_ok=True)

    meta_marker = dataroot / ".fetch-meta.done"
    if not meta_marker.exists():
        n = _with_retries("meta", lambda: _extract(f"{BASE_URL}/{VERSION}_meta.tgz", dataroot, None))
        meta_marker.write_text(f"{n}\n")
        print(f"[meta] {n} files", flush=True)

    wanted = val_keyframe_files(dataroot / VERSION, VAL_SCENES)
    (dataroot / "val_keyframes.txt").write_text("\n".join(sorted(wanted)) + "\n")
    print(f"[plan] {len(wanted)} val keyframe files", flush=True)

    for part in PARTS:
        marker = dataroot / f".fetch-part{part:02d}.done"
        if marker.exists():
            continue
        url = f"{BASE_URL}/{VERSION}{part:02d}_blobs.tgz"
        start = time.time()
        n = _with_retries(f"part{part:02d}", lambda: _extract(url, dataroot, wanted))
        marker.write_text(f"{n}\n")
        print(f"[part{part:02d}] {n} files in {(time.time() - start) / 60:.1f} min", flush=True)

    missing = [f for f in wanted if not (dataroot / f).exists()]
    print(f"[done] {len(wanted) - len(missing)}/{len(wanted)} val keyframe files present", flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
