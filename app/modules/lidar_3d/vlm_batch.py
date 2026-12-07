"""Gemini Batch API for the virtual expert: send the requests a ``collect`` run queued, write answers to the cache.

The Batch API only takes ``generateContent`` requests (docs, 06/12/2026), while the expert calls the
Interactions API. Each queued request is converted part by part (same image, prompt, JSON schema, thinking
level), and the response is turned back into what ``parse_response`` reads, so one parser and one cache serve
both paths. Records carry ``"via": "batch"`` (Batch is billed at half price).

Flow: ``nuscenes_tune_eval.py --expert-mode collect`` -> ``submit`` -> (up to 24 h) -> ``fetch`` -> rerun the
eval with ``--expert-mode cache_only``.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List

import re

from app.modules.lidar_3d.virtual_expert import VIEW_DIRECTIONS, append_cache, load_cache, parse_response

_RAW_VIEW = re.compile(r'"view_direction"\s*:\s*"([a-z_]+)"')


def is_complete(record: Dict[str, Any] | None) -> bool:
    """A cached record with a full answer (view and size); anything else may be sent again."""
    return bool(record) and "answer" in record and record["answer"].get("dimensions") is not None


def salvage_views(cache_path: Path) -> Dict[str, int]:
    """Batch answers rejected for their size often still name a valid view: append a view-only answer
    (``dimensions: None``) for each, so the heading can use it. The rejected record stays in the file."""
    cache = load_cache(cache_path)
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counts = {"salvaged": 0, "no_view": 0}
    for key, rec in cache.items():
        if rec.get("via") != "batch" or "answer" in rec:
            continue
        m = _RAW_VIEW.search(rec.get("raw") or "")
        if m is None or m.group(1) not in VIEW_DIRECTIONS:
            counts["no_view"] += 1
            continue
        append_cache(cache_path, {"key": key, "model": rec["model"], "thinking_level": rec["thinking_level"], "at": at,
                                  "via": "batch_view_salvage", "salvaged_from": rec.get("error_type"),
                                  "answer": {"view_direction": m.group(1), "dimensions": None}})
        counts["salvaged"] += 1
    return counts

# Docs: inline requests must total under 20 MB per batch; keep a margin for the JSON around the images.
MAX_INLINE_BYTES = 15_000_000
DONE_STATES = ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED")


def _openapi_schema(schema: Any) -> Any:
    """``schema`` without the JSON-Schema-only ``additionalProperties`` (the OpenAPI subset has no such key)."""
    if isinstance(schema, dict):
        return {k: _openapi_schema(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [_openapi_schema(v) for v in schema]
    return schema


def to_inlined_request(key: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """generateContent form of one ``request_params`` dict, tagged with the cache key."""
    parts = []
    for item in params["input"]:
        if item["type"] == "image":
            parts.append({"inline_data": {"mime_type": item["mime_type"], "data": base64.standard_b64decode(item["data"])}})
        elif item["type"] == "text":
            parts.append({"text": item["text"]})
        else:
            raise ValueError(f"Request {key}: input type {item['type']!r} has no batch form")
    return {
        "contents": [{"role": "user", "parts": parts}],
        "config": {
            "response_mime_type": params["response_format"]["mime_type"],
            # response_json_schema came back unenforced in batch (val, 06/12: right enum, free-form dimensions);
            # the OpenAPI-style response_schema is the other structured-output path.
            "response_schema": _openapi_schema(params["response_format"]["schema"]),
            "thinking_config": {"thinking_level": params["generation_config"]["thinking_level"].upper()},
        },
        "metadata": {"key": key},
    }


def chunks(pending: Dict[str, Dict[str, Any]], max_bytes: int = MAX_INLINE_BYTES) -> List[List[str]]:
    """Request keys grouped so each batch's inline payload stays under ``max_bytes``."""
    out: List[List[str]] = [[]]
    size = 0
    for key, params in pending.items():
        n = len(json.dumps(params))
        if out[-1] and size + n > max_bytes:
            out.append([])
            size = 0
        out[-1].append(key)
        size += n
    return [c for c in out if c]


def load_pending(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return {rec["key"]: rec["params"] for rec in (json.loads(line) for line in f if line.strip())}


def _load_state(state_path: Path) -> Dict[str, Any]:
    return json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"jobs": []}


def to_send(pending: Dict[str, Dict[str, Any]], state_path: Path, cache_path: Path,
            limit: int | None = None) -> Dict[str, Dict[str, Any]]:
    """What ``submit`` would send: no full answer yet, not in a running job, at most ``limit`` requests."""
    cached = load_cache(cache_path)
    in_flight = {k for job in _load_state(state_path)["jobs"] if job.get("fetched") is None for k in job["keys"]}
    todo = [k for k in pending if not is_complete(cached.get(k)) and k not in in_flight]
    return {k: pending[k] for k in todo[:limit]}


def submit(client: Any, pending: Dict[str, Dict[str, Any]], state_path: Path, cache_path: Path,
           limit: int | None = None) -> List[str]:
    """Create one batch job per chunk of ``to_send``; job names and their keys go to ``state_path``."""
    todo = to_send(pending, state_path, cache_path, limit)
    kinds = {(p["model"], p["generation_config"]["thinking_level"]) for p in todo.values()}
    if len(kinds) > 1:
        raise ValueError(f"Pending requests mix models or thinking levels {sorted(kinds)}; one of each per batch")
    state = _load_state(state_path)
    names: List[str] = []
    for keys in chunks(todo):
        model, thinking = todo[keys[0]]["model"], todo[keys[0]]["generation_config"]["thinking_level"]
        job = client.batches.create(
            model=model,
            src=[to_inlined_request(k, todo[k]) for k in keys],
            config={"display_name": f"vlm-expert-{len(state['jobs']) + 1}"},
        )
        state["jobs"].append({"name": job.name, "model": model, "thinking_level": thinking, "keys": keys, "fetched": None,
                              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        names.append(job.name)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")  # after each job: nothing lost on a crash
    return names


def _as_interaction(response: Any) -> SimpleNamespace:
    """A generateContent response in the shape ``parse_response`` reads (status, output_text, usage)."""
    cands = getattr(response, "candidates", None) or []
    finish = getattr(cands[0], "finish_reason", None) if cands else None
    finish = getattr(finish, "name", finish)
    u = getattr(response, "usage_metadata", None)
    return SimpleNamespace(
        status="completed" if finish == "STOP" else f"finish_reason={finish}",
        output_text=getattr(response, "text", None) if cands else None,
        errors=getattr(response, "prompt_feedback", None),
        usage=SimpleNamespace(
            total_input_tokens=getattr(u, "prompt_token_count", 0),
            total_output_tokens=getattr(u, "candidates_token_count", 0),
            total_thought_tokens=getattr(u, "thoughts_token_count", 0),
        ),
    )


def _records(job: Dict[str, Any], responses: Iterable[Any]) -> List[Dict[str, Any]]:
    responses = list(responses)
    if len(responses) != len(job["keys"]):
        raise ValueError(f"Batch {job['name']}: {len(responses)} responses for {len(job['keys'])} requests")
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for pos, item in enumerate(responses):
        meta = getattr(item, "metadata", None) or {}
        key = meta.get("key") or job["keys"][pos]  # metadata is echoed back; position is the fallback
        if key not in job["keys"]:
            raise ValueError(f"Batch {job['name']}: response for unknown key {key!r}")
        err = getattr(item, "error", None)
        result = ({"error_type": "batch_error", "error": str(err)} if err is not None
                  else parse_response(_as_interaction(item.response)))
        out.append({"key": key, "model": job["model"], "thinking_level": job["thinking_level"], "at": at,
                    "via": "batch", **result})
    return out


def fetch(client: Any, state_path: Path, cache_path: Path) -> Dict[str, int]:
    """Write the answers of finished jobs to the cache; count jobs by state. Needs only the state file: a later
    ``collect`` run may have replaced the pending requests."""
    state = json.loads(state_path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for job in state["jobs"]:
        if job.get("fetched"):
            counts["fetched_before"] = counts.get("fetched_before", 0) + 1
            continue
        remote = client.batches.get(name=job["name"])
        st = getattr(remote.state, "name", str(remote.state))
        counts[st] = counts.get(st, 0) + 1
        if st not in DONE_STATES:
            continue
        if st == "JOB_STATE_SUCCEEDED":
            for rec in _records(job, remote.dest.inlined_responses):
                append_cache(cache_path, rec)
        job["fetched"] = st
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return counts
