"""Send the virtual expert's queued requests through the Gemini Batch API, then fetch the answers into the cache.

    python scripts/nuscenes_tune_eval.py --stage eval ... --vlm-mode direction_size --expert-mode collect
    python scripts/vlm_batch.py submit     # paid: half the standard price
    python scripts/vlm_batch.py fetch      # repeat until every job is done (target: 24 h)
    python scripts/nuscenes_tune_eval.py --stage eval ... --vlm-mode direction_size --expert-mode cache_only

GEMINI_API_KEY comes from the environment or the repo's .env; it is never printed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.vlm_batch import chunks, fetch, is_complete, load_pending, salvage_views, submit  # noqa: E402
from app.modules.lidar_3d.virtual_expert import PIPELINE_CACHE_PATH, api_key, load_cache  # noqa: E402

PENDING_PATH = PIPELINE_CACHE_PATH.with_name("pending.jsonl")
STATE_PATH = PIPELINE_CACHE_PATH.with_name("batches.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["plan", "submit", "fetch", "salvage"],
                        help="plan: count only, no call; salvage: keep the view of rejected batch answers, no call")
    parser.add_argument("--limit", type=int, default=None, help="submit: send only the first N requests (a probe)")
    args = parser.parse_args()
    if args.action == "salvage":
        print(f"View-only answers: {salvage_views(PIPELINE_CACHE_PATH)}")
        return 0
    pending = load_pending(PENDING_PATH)
    cached = load_cache(PIPELINE_CACHE_PATH)
    todo = {k: p for k, p in pending.items() if not is_complete(cached.get(k))}
    print(f"{len(pending)} queued, {len(pending) - len(todo)} already cached, {len(todo)} to send "
          f"in {len(chunks(todo))} batch job(s)")
    if args.action == "plan":
        return 0
    from google import genai

    client = genai.Client(api_key=api_key())
    if args.action == "submit":
        names = submit(client, pending, STATE_PATH, PIPELINE_CACHE_PATH, limit=args.limit)
        print(f"Submitted {len(names)} job(s); state in {STATE_PATH}")
    else:
        print(f"Jobs by state: {fetch(client, STATE_PATH, PIPELINE_CACHE_PATH, pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
