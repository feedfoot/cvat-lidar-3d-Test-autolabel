"""Batch API path of the virtual expert: request conversion, chunking, submit/fetch into the cache (fake client)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from google.genai import types

from app.modules.lidar_3d.virtual_expert import load_cache, request_params
from app.modules.lidar_3d.virtual_expert import append_cache
from app.modules.lidar_3d.vlm_batch import chunks, fetch, is_complete, salvage_views, submit, to_inlined_request, to_send

GOOD = '{"view_direction": "rear", "dimensions": {"length": 4.6, "width": 1.9, "height": 1.5}}'


def _pending(n=3):
    return {f"k{i}": request_params("car", b"\xff\xd8jpeg" + bytes([i]), "gemini-3.8-flash", "low") for i in range(n)}


def _response(text=GOOD, finish="STOP"):
    return SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))], text=text,
        usage_metadata=SimpleNamespace(prompt_token_count=1500, candidates_token_count=40, thoughts_token_count=160),
    )


class _FakeBatches:
    def __init__(self):
        self.created, self.jobs = [], {}

    def create(self, model, src, config):
        name = f"batches/{len(self.created)}"
        self.created.append((model, src))
        self.jobs[name] = src
        return SimpleNamespace(name=name)

    def get(self, name):
        src = self.jobs[name]
        # Answers in reverse order, matched back by the echoed metadata.
        out = [SimpleNamespace(metadata=r["metadata"], response=_response(), error=None) for r in reversed(src)]
        out[0] = SimpleNamespace(metadata=src[-1]["metadata"], response=_response('{"view_direction": "up"}'), error=None)
        return SimpleNamespace(state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                               dest=SimpleNamespace(inlined_responses=out))


class BatchTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.state, self.cache = tmp / "batches.json", tmp / "cache.jsonl"

    def test_request_converts_to_a_valid_generate_content_request(self) -> None:
        req = to_inlined_request("k0", _pending(1)["k0"])
        parsed = types.InlinedRequest.model_validate(req)  # the SDK accepts it
        self.assertEqual(parsed.contents[0].parts[0].inline_data.data, b"\xff\xd8jpeg\x00")
        self.assertIn("view_direction", parsed.contents[0].parts[1].text)
        self.assertEqual(parsed.config.thinking_config.thinking_level, types.ThinkingLevel.LOW)
        self.assertEqual(parsed.config.response_mime_type, "application/json")
        self.assertIsNotNone(parsed.config.response_schema)  # OpenAPI form: the JSON-schema one was not enforced
        self.assertIsNone(parsed.config.response_json_schema)
        self.assertNotIn("additionalProperties", json.dumps(req["config"]["response_schema"]))
        self.assertEqual(parsed.metadata, {"key": "k0"})

    def test_rejected_answer_keeps_its_view_and_is_sent_again_for_the_size(self) -> None:
        bad = {"key": "k0", "model": "gemini-3.8-flash", "thinking_level": "low", "via": "batch",
               "error_type": "missing_key", "raw": '{"view_direction": "left_side", "dimensions": 4.75, "width": 1.9}'}
        append_cache(self.cache, bad)
        append_cache(self.cache, {**bad, "key": "k1", "raw": '{"view_direction": "up"}'})
        self.assertEqual(salvage_views(self.cache), {"salvaged": 1, "no_view": 1})
        rec = load_cache(self.cache)["k0"]
        self.assertEqual(rec["answer"], {"view_direction": "left_side", "dimensions": None})
        self.assertFalse(is_complete(rec))
        client = SimpleNamespace(batches=_FakeBatches())
        submit(client, _pending(3), self.state, self.cache, limit=2)
        self.assertEqual([r["metadata"]["key"] for r in client.batches.created[0][1]], ["k0", "k1"])
        self.assertEqual(list(to_send(_pending(3), self.state, self.cache, limit=2)), ["k2"])  # k0, k1 in flight

    def test_failed_resend_does_not_replace_the_salvaged_view(self) -> None:
        view_only = {"key": "k0", "answer": {"view_direction": "rear", "dimensions": None}}
        append_cache(self.cache, view_only)
        append_cache(self.cache, {"key": "k0", "error_type": "batch_error", "error": "internal"})
        self.assertEqual(load_cache(self.cache)["k0"], view_only)
        full = {"key": "k0", "answer": json.loads(GOOD)}
        append_cache(self.cache, full)
        self.assertEqual(load_cache(self.cache)["k0"], full)

    def test_chunks_respect_the_size_cap(self) -> None:
        pending = _pending(5)
        one = len(json.dumps(pending["k0"]))
        self.assertEqual([len(c) for c in chunks(pending, max_bytes=2 * one + 10)], [2, 2, 1])

    def test_submit_then_fetch_fills_the_cache_once(self) -> None:
        client = SimpleNamespace(batches=_FakeBatches())
        pending = _pending(3)
        self.assertEqual(len(submit(client, pending, self.state, self.cache)), 1)
        self.assertEqual(submit(client, pending, self.state, self.cache), [])  # in flight: not sent twice
        self.assertEqual(fetch(client, self.state, self.cache), {"JOB_STATE_SUCCEEDED": 1})
        cache = load_cache(self.cache)
        self.assertEqual(sorted(cache), ["k0", "k1", "k2"])
        self.assertEqual(cache["k0"]["answer"]["view_direction"], "rear")
        self.assertEqual(cache["k2"]["error_type"], "missing_key")  # the bad answer is kept as an error
        self.assertEqual(cache["k1"]["thinking_level"], "low")  # from the state file, not the pending requests
        self.assertEqual((cache["k1"]["via"], cache["k1"]["usage"]["thought_tokens"]), ("batch", 160))
        self.assertEqual(fetch(client, self.state, self.cache), {"fetched_before": 1})
        self.assertEqual(len(submit(client, pending, self.state, self.cache)), 1)  # only the rejected answer again
        self.assertEqual([r["metadata"]["key"] for r in client.batches.created[1][1]], ["k2"])


if __name__ == "__main__":
    unittest.main()
