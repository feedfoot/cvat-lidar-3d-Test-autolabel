"""Virtual expert (AutoExpert's VLM step): ask a vision-language model which side of an object a camera sees,
and its size, then turn the answer into a heading in the LIDAR_TOP frame.

The model is called through the Gemini API (`google-genai`, Interactions API, JSON-schema output, ``store=False``).
Only the nuScenes camera image and the prompt are sent. Measured on GT boxes in GĐ1
(docs/autoexpert/g1-vlm-probe.md): ``gemini-3.8-flash`` at thinking ``low`` on crops is right on head/tail for
95% of cars and of trucks/buses; pedestrians and two-wheelers failed, so they are not asked.

Bump PROMPT_VERSION on any change to the prompt or the schema: it is part of every cache key.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.nuscenes_pipeline import _box_corners_3d
from app.modules.lidar_3d.nuscenes_profile import wrap_angle
from app.modules.lidar_3d.qc_rules import _PRIORS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# USD per 1M tokens (input, output incl. thinking), aistudio.google.com/docs/pricing, read 2026-12-06
PRICES = {"gemini-4-hydrogen": (1.50, 7.50), "gemini-3.8-flash": (0.75, 3.75), "gemini-3.1-flash-lite": (0.25, 1.50)}
MIN_THINKING = {"gemini-4-hydrogen": "low", "gemini-3.8-flash": "low", "gemini-3.1-flash-lite": "minimal"}
# aistudio.google.com/docs/thinking, read 2026-12-06
THINKING_LEVELS = {
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "gemini-3.1-flash-lite": ("minimal", "low", "medium", "high"),
}
API_KEY_ENV = "GEMINI_API_KEY"

MIN_Z_M = 0.25  # same near-plane cut as project_lidar_points_to_cam
VARIANTS = ("full", "crop")
CROP_SCALE = 3.0
CROP_MIN_PX = 512
MAX_SIDE_PX = 1568
GREEN = (0, 255, 0)

PROMPT_VERSION = "v2"

VIEW_DIRECTIONS = ("front", "rear", "left_side", "right_side", "unknown")

OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "view_direction": {"type": "string", "enum": list(VIEW_DIRECTIONS)},
        "dimensions": {
            "type": "object",
            "properties": {
                "length": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"},
            },
            "required": ["length", "width", "height"],
            "additionalProperties": False,
        },
    },
    "required": ["view_direction", "dimensions"],
    "additionalProperties": False,
}


def build_prompt(category: str, prior_lwh: Sequence[float]) -> str:
    length, width, height = (float(v) for v in prior_lwh)
    return f"""You are an expert annotator of 3D bounding boxes for autonomous driving data.

The image comes from one of the cameras of a car. The object to annotate is inside the green rectangle.
Object class: {category}.
Average size of this class: length {length:.2f} m, width {width:.2f} m, height {height:.2f} m.

Step 1. Decide which side of the object faces the camera most clearly:
- "front": you see mainly the front of the object (it faces the camera).
- "rear": you see mainly the back of the object (it faces away from the camera).
- "left_side" or "right_side": you see mainly its side. Answer "left_side" when the front of the object
  points to the left of the image, and "right_side" when it points to the right of the image.
Check your answer against the scene: lane markings, the direction of traffic in that lane, where the
object is parked, wheels, lights, windshields, or which way a person's face and feet point.
Answer "unknown" only if the image does not show the object well enough to decide.

Step 2. Estimate the real size of this particular object in metres (length along its heading, width,
height). Start from the class average and adjust it for the specific type you see (for example a small
hatchback versus a large SUV, a child versus an adult, a rigid truck versus an articulated one).

Answer with this JSON object only, no other text:
{{"view_direction": "front" | "rear" | "left_side" | "right_side" | "unknown",
 "dimensions": {{"length": <metres>, "width": <metres>, "height": <metres>}}}}"""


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


# ---------------------------------------------------------------- API call and cache


def load_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    """Last record per key, except that an error never replaces an answer (a question sent again may fail)."""
    cache: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return cache
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # cut by a crash or a full disk: that question is asked again
                logger.warning("VLM cache %s: line %d is damaged, skipped", path, lineno)
                continue
            if "answer" in rec or "answer" not in cache.get(rec["key"], {}):
                cache[rec["key"]] = rec
    return cache


def append_cache(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # a cut last line must not swallow this record
                f.write(b"\n")
        f.write((json.dumps(record) + "\n").encode("utf-8"))


def request_params(category: str, jpeg: bytes, model: str, thinking: str) -> Dict[str, Any]:
    """Arguments of client.interactions.create. Temperature stays at the model default: the docs do not say 0 is OK."""
    return {
        "model": model,
        "input": [
            {"type": "image", "mime_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode("ascii")},
            {"type": "text", "text": build_prompt(category, _PRIORS[category])},
        ],
        "response_format": {"type": "text", "mime_type": "application/json", "schema": OUTPUT_SCHEMA},
        "generation_config": {"thinking_level": thinking},
        "store": False,  # do not keep the request (images) on Google's side for later retrieval
    }


def _usage(interaction: Any) -> Dict[str, int]:
    u = getattr(interaction, "usage", None)
    get = lambda name: int(getattr(u, name, None) or 0)  # noqa: E731
    return {"input_tokens": get("total_input_tokens"), "output_tokens": get("total_output_tokens"),
            "thought_tokens": get("total_thought_tokens")}


def validate_answer(answer: Any) -> Optional[Tuple[str, str]]:
    """(error type, message) if the answer does not follow OUTPUT_SCHEMA, else None."""
    if not isinstance(answer, dict) or not isinstance(answer.get("dimensions"), dict) or "view_direction" not in answer:
        return "missing_key", "expected view_direction and dimensions"
    if answer["view_direction"] not in VIEW_DIRECTIONS:
        return "bad_view", f"unknown view_direction {answer['view_direction']!r}"
    dims = answer["dimensions"]
    for k in ("length", "width", "height"):
        v = dims.get(k)
        if k not in dims:
            return "missing_key", f"dimensions.{k} missing"
        try:
            good = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0
        except OverflowError:  # a huge integer
            good = False
        if not good:
            return "bad_size", f"dimensions.{k}={v!r} is not a number > 0"
    return None


def parse_response(interaction: Any) -> Dict[str, Any]:
    """Answer, or the reason there is none, with the raw text. Never guesses a missing answer."""
    usage = _usage(interaction)
    text = getattr(interaction, "output_text", None)
    if interaction.status != "completed":  # blocked, cut by max tokens, failed, ...
        errors = getattr(interaction, "errors", None)
        return {"error_type": "status", "error": f"status={interaction.status}",
                "details": str(errors) if errors else None, "raw": text, "usage": usage}
    if not text:
        return {"error_type": "no_text", "error": "completed without output text", "usage": usage}
    try:
        answer = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"error_type": "invalid_json", "error": f"invalid JSON: {exc}", "raw": text, "usage": usage}
    bad = validate_answer(answer)
    if bad is not None:
        return {"error_type": bad[0], "error": bad[1], "raw": text, "usage": usage}
    return {"answer": answer, "usage": usage}


def cost_usd(model: str, usage: Dict[str, int]) -> float:
    """Thinking is billed at the output price; total_output_tokens excludes it (docs: output + thinking)."""
    price_in, price_out = PRICES[model]
    return (usage["input_tokens"] * price_in + (usage["output_tokens"] + usage["thought_tokens"]) * price_out) / 1e6


def api_key(env_file: Path = PROJECT_ROOT / ".env") -> str:
    """GEMINI_API_KEY from the environment, else from the worktree's .env. Never printed."""
    key = os.environ.get(API_KEY_ENV)
    if not key and env_file.is_file():
        from dotenv import dotenv_values

        key = dotenv_values(str(env_file)).get(API_KEY_ENV)
    if not key:
        raise ConfigurationError(f"{API_KEY_ENV} is not set (environment or {env_file}); no call was made")
    return key


# ---------------------------------------------------------------- pipeline use

# G1 (docs/autoexpert/g1-vlm-probe.md): the cheapest model that passed, and the classes it passed for.
VLM_MODEL = "gemini-3.8-flash"
VLM_THINKING = "low"
VLM_CLASSES = frozenset({"car", "truck", "bus"})
MIN_SCORE_2D = 0.3  # the paper's 2D score floor for asking the VLM
VLM_MODES = ("off", "direction", "direction_size")
EXPERT_MODES = ("live", "collect", "cache_only")
PIPELINE_CACHE_PATH = PROJECT_ROOT / "workspaces" / "vlm_cache" / "pipeline.jsonl"
JPEG_QUALITY = 90
API_TIMEOUT_MS = 60_000  # per attempt; the SDK default is no timeout
API_ATTEMPTS = 2  # SDK retries on 429 / 5xx, on top of the one retry in VirtualExpert._call
MAX_API_ERRORS_IN_A_ROW = 3
TRANSIENT_ERRORS = ("batch_error", "status")  # cached, but asked again: the model gave no answer to keep

ImageLoader = Callable[[str, str], np.ndarray]


@dataclass(frozen=True)
class ExpertAnswer:
    """What the VLM said about one object: the side the camera sees, its heading in LIDAR_TOP (None for
    'unknown') and its size [l, w, h] in metres (None when only the view could be read, see
    vlm_batch.salvage_views)."""

    view: str
    yaw_lidar: Optional[float]
    lwh: Optional[Tuple[float, float, float]]


def yaw_from_view(view: str, T_lidar_to_cam: np.ndarray, center_xy: Sequence[float]) -> Optional[float]:
    """Heading in the LIDAR_TOP frame implied by ``view`` for an object centred at ``center_xy``."""
    return label_to_yaw(view, ray_azimuth(camera_center_lidar(T_lidar_to_cam), center_xy))


def request_key(sample_token: str, camera: str, box2d: Sequence[float], category: str, model: str,
                thinking: str) -> str:
    """Cache key: the crop sent (sample, camera, 2D box to the pixel), the class and everything that shapes the
    answer."""
    box = ",".join(f"{float(v):.0f}" for v in box2d)
    return "|".join((sample_token, camera, box, category, PROMPT_VERSION, model, thinking))


class VirtualExpert:
    """Asks the VLM about one object at a time, with a jsonl cache shared by every run.

    Modes:
    - ``live``: a cache miss calls the API (one retry); an API error twice gives no answer and is not cached,
      and MAX_API_ERRORS_IN_A_ROW of them raise ConfigurationError (no key, no quota, no network).
    - ``collect``: a cache miss is queued in ``pending`` for the Batch API and gives no answer.
    - ``cache_only``: a cache miss gives no answer.
    With ``need_size``, a cached view-only answer counts as a miss in ``live`` and ``collect``.
    ``stats`` counts every outcome, so a run reports how many objects were really asked.
    """

    def __init__(self, client: Any, image_loader: ImageLoader, *, mode: str = "live",
                 cache_path: Path = PIPELINE_CACHE_PATH, model: str = VLM_MODEL, thinking: str = VLM_THINKING,
                 need_size: bool = False) -> None:
        if mode not in EXPERT_MODES:
            raise ValueError(f"Unknown virtual expert mode {mode!r}; choose from {EXPERT_MODES}")
        if model not in PRICES or thinking not in THINKING_LEVELS[model]:
            raise ValueError(f"Model {model!r} with thinking {thinking!r} is not supported")
        if mode == "live" and client is None:
            raise ValueError("Virtual expert in live mode needs a Gemini client")
        self.client, self.image_loader, self.mode = client, image_loader, mode
        self.cache_path, self.model, self.thinking = cache_path, model, thinking
        self.need_size = need_size
        self.cache = load_cache(cache_path)
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.stats: Dict[str, int] = {}
        self._errors_in_a_row = 0

    def _count(self, outcome: str) -> None:
        self.stats[outcome] = self.stats.get(outcome, 0) + 1

    def _call(self, key: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        last_exc: Optional[BaseException] = None
        result: Optional[Dict[str, Any]] = None
        for _attempt in range(2):
            try:
                result = parse_response(self.client.interactions.create(**params))
            except Exception as exc:  # API, network or timeout: retried once, never cached
                last_exc = exc
                continue
            if "answer" in result:
                break
        if result is None:
            self._count("api_error")
            logger.warning("Virtual expert: API call failed twice (%s)", type(last_exc).__name__)
            self._errors_in_a_row += 1
            if self._errors_in_a_row >= MAX_API_ERRORS_IN_A_ROW:
                raise ConfigurationError(
                    f"Gemini API failed for {self._errors_in_a_row} questions in a row "
                    f"({type(last_exc).__name__}, code {getattr(last_exc, 'code', '?')}); stopped asking"
                )
            return None
        self._errors_in_a_row = 0
        record = {"key": key, "model": self.model, "thinking_level": self.thinking,
                  "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
        self.cache[key] = record
        append_cache(self.cache_path, record)
        self._count("called")
        return record

    def ask(self, sample_token: str, cam: Any, box7: Sequence[float], category: str
            ) -> Tuple[Optional[ExpertAnswer], str]:
        """Answer for one object seen by ``cam`` (a NuScenesCameraCalib), or None with the reason."""
        if category not in VLM_CLASSES:
            return None, "class not asked"
        b = box_2d(box7, cam.K, cam.T_lidar_to_cam, cam.width, cam.height)
        if b is None:
            self._count("not_in_camera")
            return None, "not in camera"
        key = request_key(sample_token, cam.name, b, category, self.model, self.thinking)
        record = self.cache.get(key)
        if (self.need_size and self.mode != "cache_only" and record is not None
                and "answer" in record and record["answer"]["dimensions"] is None):
            record = None  # view-only: ask again for the size
        if self.mode != "cache_only" and record is not None and record.get("error_type") in TRANSIENT_ERRORS:
            record = None
        if record is not None:
            self._count("cache_hit")
        elif self.mode == "cache_only":
            self._count("not_cached")
            return None, "not cached"
        else:
            image = self.image_loader(sample_token, cam.name)
            ok, jpeg = cv2.imencode(".jpg", render_variant(image, b, "crop"), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise ValueError(f"Sample {sample_token}: cannot encode the {cam.name} crop")
            params = request_params(category, jpeg.tobytes(), self.model, self.thinking)
            if self.mode == "collect":
                self.pending[key] = params
                self._count("pending")
                return None, "pending batch"
            record = self._call(key, params)
            if record is None:
                return None, "API error"
        if "answer" not in record:
            self._count("bad_answer")
            return None, str(record.get("error"))
        ans = record["answer"]
        dims = ans["dimensions"]
        self._count("answered")
        if dims is None:
            self._count("view_only")
        return ExpertAnswer(
            view=ans["view_direction"],
            yaw_lidar=yaw_from_view(ans["view_direction"], cam.T_lidar_to_cam, box7[:2]),
            lwh=None if dims is None else (float(dims["length"]), float(dims["width"]), float(dims["height"])),
        ), "ok"


def make_expert(vlm_mode: str, expert_mode: str, image_loader: ImageLoader, *, client: Any = None,
                cache_path: Path = PIPELINE_CACHE_PATH) -> Optional[VirtualExpert]:
    """Preflight for ``vlm_mode``: None when off, else a ready expert.

    Live mode without a client builds one from GEMINI_API_KEY and checks the key and the model with one
    ``models.get`` (metadata, not billed). Any failure is a ConfigurationError, before the first frame.
    """
    if vlm_mode not in VLM_MODES:
        raise ConfigurationError(f"vlm_mode must be one of {VLM_MODES}, got {vlm_mode!r}")
    if vlm_mode == "off":
        return None
    if expert_mode not in EXPERT_MODES:
        raise ConfigurationError(f"Virtual expert mode must be one of {EXPERT_MODES}, got {expert_mode!r}")
    if expert_mode == "live" and client is None:
        from google import genai

        client = genai.Client(api_key=api_key(), http_options={
            "timeout": API_TIMEOUT_MS, "retry_options": {"attempts": API_ATTEMPTS}})
        try:
            client.models.get(model=VLM_MODEL)
        except Exception as exc:  # the SDK raises several error types; the message may echo request details
            raise ConfigurationError(
                f"Gemini API not reachable for {VLM_MODEL} ({type(exc).__name__}, code {getattr(exc, 'code', '?')})"
            ) from None
    return VirtualExpert(client, image_loader, mode=expert_mode, cache_path=cache_path,
                         need_size=vlm_mode == "direction_size")
