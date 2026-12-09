"""Pre-label a CVAT task as soon as it is created -> wait for its data -> run the AutoExpert module -> upload
through the non-destructive merger (safe append, undoable with rollback).

Two triggers: the CVAT webhook ``create:task`` (needs CVAT's egress proxy to allow the sidecar), or ``watch_project``,
which polls one CVAT project for new tasks (AUTOEXPERT_WATCH_PROJECT_ID)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from app.core.enums import BackendType, JobState
from app.cvat.task_service import TaskService

logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Signature-256"
DEFAULT_MODULE_ID = "autoexpert_3d"
POLL_S = 10.0
WATCH_POLL_S = 15.0
DATA_TIMEOUT_S = 3600.0  # CVAT fires create:task before the files are uploaded and decoded
_TERMINAL = {JobState.COMPLETED, JobState.CANCELLED, JobState.FAILED}


def verify_signature(secret: str, body: bytes, header: Optional[str]) -> bool:
    """CVAT signs the raw body: ``X-Signature-256: sha256=<hex HMAC-SHA256 with the webhook secret>``."""
    if not secret or not header:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


class AutoPrelabeler:
    """One background thread per created task; ``status`` keeps the last state per task for the API."""

    def __init__(
        self,
        job_runner: Any,
        cvat_client_factory: Callable[[], Any],
        module_id: str = DEFAULT_MODULE_ID,
        poll_s: float = POLL_S,
        data_timeout_s: float = DATA_TIMEOUT_S,
    ) -> None:
        self.job_runner = job_runner
        self.cvat_client_factory = cvat_client_factory
        self.module_id = module_id
        self.poll_s = poll_s
        self.data_timeout_s = data_timeout_s
        self.status: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def on_event(self, payload: Dict[str, Any]) -> Optional[int]:
        """Start pre-labelling for ``create:task``; other events are ignored. Returns the task id it took."""
        if payload.get("event") != "create:task":
            return None
        return self.start(int(payload["task"]["id"]))

    def start(self, task_id: int) -> int:
        """Pre-label ``task_id`` in the background, unless that is already under way."""
        with self._lock:
            if self.status.get(task_id, {}).get("state") in ("waiting_for_data", "running"):
                return task_id  # CVAT retries a delivery it thinks failed
            self.status[task_id] = {"state": "waiting_for_data"}
        threading.Thread(target=self._run, args=(task_id,), daemon=True, name=f"prelabel-{task_id}").start()
        return task_id

    def watch_project(self, project_id: int, poll_s: float = WATCH_POLL_S) -> threading.Thread:
        """Pre-label every task created in ``project_id`` from now on; tasks that exist already are left alone."""
        seen = set(self._list_task_ids(project_id))

        def loop() -> None:
            while True:
                time.sleep(poll_s)
                try:
                    new = [t for t in self._list_task_ids(project_id) if t not in seen]
                except Exception:  # CVAT down or restarting: try again next round
                    logger.exception("Listing tasks of project %s failed", project_id)
                    continue
                for task_id in sorted(new):
                    seen.add(task_id)
                    logger.info("New task %s in project %s: pre-labelling", task_id, project_id)
                    self.start(task_id)

        thread = threading.Thread(target=loop, daemon=True, name=f"watch-project-{project_id}")
        thread.start()
        return thread

    def _list_task_ids(self, project_id: int) -> list:
        client = self.cvat_client_factory()
        try:
            return client.list_task_ids(project_id)
        finally:
            client.close()

    def _set(self, task_id: int, **fields: Any) -> None:
        with self._lock:
            self.status[task_id] = {**self.status.get(task_id, {}), **fields}

    def _run(self, task_id: int) -> None:
        try:
            meta = self._wait_for_data(task_id)
            if meta is None:
                return
            job = self.job_runner.start_job(
                task_meta=meta, module_id=self.module_id, backend_type=BackendType.LOCAL, params={}
            )
            self._set(task_id, state="running", job_id=job.job_id)
            final = self._wait_for_job(job.job_id)
            if final.state != JobState.COMPLETED:
                self._set(task_id, state=final.state.value, error=final.error or "")
                return
            _, receipt = self.job_runner.upload_job(job.job_id)
            self._set(task_id, state="uploaded", receipt=receipt.model_dump())
            logger.info("Task %s pre-labelled by %s (run %s)", task_id, self.module_id, job.job_id)
        except Exception as exc:  # a background thread: the error goes to the status API and the log
            logger.exception("Pre-label of task %s failed", task_id)
            self._set(task_id, state="failed", error=str(exc))

    def _wait_for_data(self, task_id: int):
        deadline = time.monotonic() + self.data_timeout_s
        while True:
            client = self.cvat_client_factory()
            try:
                task = client.get_task(task_id)
                jobs = task.get("jobs")  # CVAT 2.x: {"count": ..., "url": ...}
                job_count = jobs.get("count", 0) if isinstance(jobs, dict) else len(jobs or [])
                if int(task.get("size") or 0) > 0 and job_count > 0:
                    if str(task.get("dimension") or "2d").lower() != "3d":
                        self._set(task_id, state="skipped", error="not a 3D task")
                        return None
                    meta, _ = TaskService(client).inspect_task(task_id=task_id)
                    return meta
            finally:
                client.close()
            if time.monotonic() > deadline:
                raise TimeoutError(f"Task {task_id} got no data within {self.data_timeout_s:.0f} s")
            time.sleep(self.poll_s)

    def _wait_for_job(self, job_id: str):
        while True:
            status = self.job_runner.get_job(job_id)
            if status.state in _TERMINAL:
                return status
            time.sleep(self.poll_s)
