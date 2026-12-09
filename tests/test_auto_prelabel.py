"""create:task webhook -> wait for data -> run -> upload, with CVAT and the job runner faked."""

import hashlib
import hmac
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from app.core.enums import JobState
from app.pipeline import auto_prelabel as ap


class FakeClient:
    def __init__(self, tasks):
        self.tasks = tasks

    def get_task(self, task_id):
        return self.tasks.pop(0) if len(self.tasks) > 1 else self.tasks[0]

    def close(self):
        pass


class FakeRunner:
    def __init__(self, final_state=JobState.COMPLETED):
        self.final_state, self.started, self.uploaded = final_state, [], []

    def start_job(self, **kw):
        self.started.append(kw)
        return SimpleNamespace(job_id="j1")

    def get_job(self, job_id):
        return SimpleNamespace(state=self.final_state, error="boom" if self.final_state == JobState.FAILED else None)

    def upload_job(self, job_id):
        self.uploaded.append(job_id)
        return None, SimpleNamespace(model_dump=lambda: {"created": 3})


def wait_state(pre, task_id, states):
    for _ in range(200):
        if pre.status.get(task_id, {}).get("state") in states:
            return pre.status[task_id]
        time.sleep(0.01)
    raise AssertionError(pre.status)


class AutoPrelabelTest(unittest.TestCase):
    def setUp(self):
        meta = SimpleNamespace(task_id=7)
        self.inspect = mock.patch.object(ap.TaskService, "inspect_task", return_value=(meta, {})).start()
        mock.patch.object(ap.TaskService, "__init__", return_value=None).start()
        self.addCleanup(mock.patch.stopall)

    def make(self, tasks, runner):
        client = FakeClient(tasks)
        return ap.AutoPrelabeler(runner, lambda: client, poll_s=0.001, data_timeout_s=5)

    def test_signature(self):
        body = b'{"event": "create:task"}'
        good = "sha256=" + hmac.new(b"s3", body, hashlib.sha256).hexdigest()
        self.assertTrue(ap.verify_signature("s3", body, good))
        self.assertFalse(ap.verify_signature("s3", body + b" ", good))
        self.assertFalse(ap.verify_signature("", body, good))
        self.assertFalse(ap.verify_signature("s3", body, None))

    def test_waits_for_data_then_runs_and_uploads(self):
        runner = FakeRunner()
        empty = {"size": 0, "jobs": {"count": 0}, "dimension": "3d"}
        ready = {"size": 41, "jobs": {"count": 1}, "dimension": "3d"}
        pre = self.make([empty, empty, ready], runner)
        self.assertEqual(pre.on_event({"event": "create:task", "task": {"id": 7}}), 7)
        st = wait_state(pre, 7, {"uploaded", "failed"})
        self.assertEqual(st["state"], "uploaded", st)
        self.assertEqual(runner.started[0]["module_id"], "autoexpert_3d")
        self.assertEqual(runner.uploaded, ["j1"])

    def test_failed_run_is_not_uploaded(self):
        runner = FakeRunner(JobState.FAILED)
        pre = self.make([{"size": 1, "jobs": {"count": 1}, "dimension": "3d"}], runner)
        pre.on_event({"event": "create:task", "task": {"id": 7}})
        st = wait_state(pre, 7, {"failed"})
        self.assertEqual(st["error"], "boom")
        self.assertEqual(runner.uploaded, [])

    def test_watch_project_starts_only_new_tasks(self):
        runner = FakeRunner()
        client = FakeClient([{"size": 1, "jobs": {"count": 1}, "dimension": "3d"}])
        listings = [[5, 4], [6, 5, 4], [6, 5, 4]]
        client.list_task_ids = lambda project_id: listings.pop(0) if len(listings) > 1 else listings[0]
        pre = ap.AutoPrelabeler(runner, lambda: client, poll_s=0.001, data_timeout_s=5)
        pre.watch_project(10, poll_s=0.01)
        self.assertEqual(wait_state(pre, 6, {"uploaded", "failed"})["state"], "uploaded")
        time.sleep(0.05)
        self.assertEqual(sorted(pre.status), [6])  # 4 and 5 existed before the watch began

    def test_2d_task_and_other_events_are_skipped(self):
        runner = FakeRunner()
        pre = self.make([{"size": 5, "jobs": {"count": 1}, "dimension": "2d"}], runner)
        self.assertIsNone(pre.on_event({"event": "update:task", "task": {"id": 7}}))
        pre.on_event({"event": "create:task", "task": {"id": 7}})
        self.assertEqual(wait_state(pre, 7, {"skipped"})["state"], "skipped")
        self.assertEqual(runner.started, [])


if __name__ == "__main__":
    unittest.main()
