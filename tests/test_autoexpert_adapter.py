"""AutoExpert adapter: label mapping, global -> LIDAR_TOP cuboids, and a run against a fake worker."""

import json
import math
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import numpy as np

from app.core.exceptions import CancelledError, InferenceError
from app.cvat.task_service import CVATLabelInfo
from app.modules.lidar_3d import autoexpert_adapter as ae


def labels(*names):
    return [CVATLabelInfo(id=i, name=n, type="cuboid") for i, n in enumerate(names)]


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


class LabelMapTest(unittest.TestCase):
    def test_exact_dotted_and_ten_class_parents(self):
        m = ae.label_map(labels("car", "human.pedestrian.adult", "pedestrian", "movable_object.trafficcone"))
        self.assertEqual(m["car"], "car")
        self.assertEqual(m["adult"], "human.pedestrian.adult")
        self.assertEqual(m["child"], "pedestrian")
        self.assertEqual(m["traffic_cone"], "movable_object.trafficcone")
        self.assertEqual(m["emergency_vehicle"], "car")
        self.assertNotIn("debris", m)


class BoxesToShapesTest(unittest.TestCase):
    def test_global_box_lands_in_lidar_frame_with_cvat_layout(self):
        # LiDAR at (100, 200, 1) in the world, turned 90 deg: world +y is LiDAR +x.
        T = np.eye(4)
        T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        T[:3, 3] = [100, 200, 1]
        box = {"translation": [100, 210, 1], "size": [1.9, 4.5, 1.5], "rotation": yaw_quat(math.pi / 2),
               "detection_name": "car", "detection_score": 0.8}
        low = dict(box, detection_score=0.1)
        shapes = ae.boxes_to_shapes(3, [box, low], T, {"car": "car"}, 0.3, "autoexpert_3d")
        self.assertEqual(len(shapes), 1)
        p = shapes[0].points
        np.testing.assert_allclose(p[:3], [10, 0, 0], atol=1e-4)  # 10 m straight ahead
        np.testing.assert_allclose(p[3:9], [0, 0, 0, 4.5, 1.9, 1.5], atol=1e-4)  # heading along LiDAR x, l w h
        self.assertEqual((shapes[0].frame, shapes[0].label, len(p)), (3, "car", 16))


class FakeWorker(BaseHTTPRequestHandler):
    state = {"polls": 0, "cancelled": False, "final": "done"}

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path.endswith("/cancel"):
            FakeWorker.state["cancelled"] = True
        self._send({"run_id": "r1"})

    def do_GET(self):
        FakeWorker.state["polls"] += 1
        if FakeWorker.state["polls"] < 2:
            return self._send({"state": "running", "stage": "sam_masks", "stage_index": 2, "stage_count": 6})
        if FakeWorker.state["final"] == "failed":
            return self._send({"state": "failed", "error": "no map"})
        self._send({"state": "done", "results": {"tokA": []}})

    def log_message(self, *a):
        pass


class RunWorkerTest(unittest.TestCase):
    def setUp(self):
        FakeWorker.state = {"polls": 0, "cancelled": False, "final": "done"}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeWorker)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{self.server.server_port}"
        self.patches = [mock.patch.object(ae, "WORKER_URL", url), mock.patch.object(ae, "POLL_S", 0.01)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.server.shutdown()
        self.server.server_close()

    def test_waits_for_results(self):
        self.assertEqual(ae.AutoExpertAdapter()._run_worker(["tokA"], None), {"tokA": []})

    def test_failed_run_raises_with_reason(self):
        FakeWorker.state["final"] = "failed"
        with self.assertRaisesRegex(InferenceError, "no map"):
            ae.AutoExpertAdapter()._run_worker(["tokA"], None)

    def test_missing_frame_answer_raises(self):
        with self.assertRaisesRegex(InferenceError, "no answer for 1 frames"):
            ae.AutoExpertAdapter()._run_worker(["tokA", "tokB"], None)

    def test_stop_cancels_the_worker_run(self):
        with self.assertRaises(CancelledError):
            ae.AutoExpertAdapter()._run_worker(["tokA"], lambda: True)
        self.assertTrue(FakeWorker.state["cancelled"])


if __name__ == "__main__":
    unittest.main()
