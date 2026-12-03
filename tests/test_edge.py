import time
import unittest

import numpy as np

from fear_edge_tracker import Detection, EdgeTracker

SEED = Detection((12, 12, 8, 8), 3)


class FakeModels:
    def template(self, image, box):
        return np.ones(4)

    def track(self, image, prediction, template):
        mode = image[0, 0, 0]
        if mode == 1:
            time.sleep(.15)
        if mode == 2:
            return (40, 40, 8, 8), .99
        if mode == 3:
            return prediction, .1
        return prediction, .99

    def detect(self, image):
        return [Detection((4, 4, 8, 8), 3)]


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.edge = EdgeTracker(FakeModels, clock=lambda: self.now)
        self.addCleanup(self.edge.close)
        self.assertTrue(self.edge.wait_ready(5), self.edge.last_error)

    def submit(self, index, mode=0, seed=None, capture=None, debug=False):
        frame = np.full((64, 64, 3), mode, np.uint8)
        return self.edge.submit(index, index/30 if capture is None else capture, frame, seed=seed, debug=debug)

    def idle(self):
        self.assertTrue(self.edge.wait_idle(2), self.edge.last_error)

    def start_seed(self):
        self.assertEqual(self.submit(0, seed=SEED).status, "acquiring")
        self.idle()

    def test_delayed_measurement_and_latest_pending_frame(self):
        self.start_seed()
        self.assertEqual(self.submit(1, 1).measurement_frame, 0)
        self.wait_started()
        for frame in range(2, 8):
            self.assertEqual(self.submit(frame).measurement_frame, 0)
        self.idle()
        self.assertEqual(self.submit(8).measurement_frame, 7)

    def test_recovery_requires_two_fresh_confirmations(self):
        self.start_seed()
        self.submit(1, 2)
        self.idle()
        self.assertEqual(self.submit(2).status, "lost")
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "detector_correction")
        self.assertEqual(self.submit(3).status, "lost")
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "confirmation_pending")
        self.assertEqual(self.submit(4, 3).status, "lost")
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "low_score_or_invalid")
        for frame in (5, 6, 7):
            self.assertEqual(self.submit(frame).status, "lost")
            self.idle()
        self.assertEqual(self.submit(8).status, "tracking")

    def wait_started(self):
        deadline = time.monotonic() + 2
        while self.edge._started is None and time.monotonic() < deadline:
            time.sleep(.002)
        self.assertIsNotNone(self.edge._started)

    def test_freshness_is_strict(self):
        self.start_seed()
        self.submit(1, 1)
        self.wait_started()
        self.assertEqual(self.submit(2, capture=.40).status, "tracking")
        self.assertEqual(self.submit(3, capture=.40001).status, "lost")

    def test_debug_reports_exact_loss_and_detector_handoff(self):
        self.start_seed()
        frame = self.submit(1, 2, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, 2/30)
        self.assertEqual(frame.status, "tracking")
        self.assertEqual(snapshot["result"].status, "lost")
        self.assertEqual(snapshot["loss"]["reason"], "tracker_prediction_iou_low")
        self.assertLess(snapshot["decision"]["prediction_iou"], snapshot["decision"]["iou_threshold"])
        self.assertEqual(snapshot["next_operation"], "detect")
        self.assertTrue(snapshot["previews"])
        next_frame = self.submit(2, debug=True)
        self.idle()
        self.assertIsNone(self.edge.debug_snapshot(frame, 2/30))
        recovered = self.edge.debug_snapshot(next_frame, 3/30)
        outcome = recovered["decision"]
        self.assertTrue(outcome["reset"])
        self.assertEqual(recovered["result"].status, "lost")
        np.testing.assert_allclose(recovered["result"].box, outcome["box"])
        self.assertEqual(outcome["decision"], "detector_correction")
        self.assertEqual(outcome["search_crops"][0]["box"], snapshot["previews"][0])
        self.assertEqual(outcome["candidates"][0]["reason"], "selected")

    def test_debug_freshness_loss_defers_detector(self):
        self.start_seed()
        frame = self.submit(1, capture=.41, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, .44)
        self.assertEqual(snapshot["loss"]["reason"], "measurement_timeout")
        self.assertIsNone(snapshot["decision"])
        self.assertEqual(snapshot["next_operation"], "detect")
        self.submit(2, capture=.44, debug=True)
        self.idle()
        self.assertEqual(self.edge.last_decision["engine"], "detect")

    def test_stall_boundary_and_restart(self):
        self.start_seed()
        self.submit(1, 1)
        self.wait_started()
        self.now = 9.999
        self.assertEqual(self.submit(2).status, "tracking")
        self.now = 10.
        self.assertEqual(self.submit(3).status, "stalled")
        self.edge.restart_worker()
        self.assertTrue(self.edge.wait_ready(5), self.edge.last_error)
        self.assertIsNone(self.submit(4).box)
        self.submit(5, seed=SEED)
        self.idle()
        self.assertEqual(self.submit(6).status, "tracking")

    def test_reset_invalidates_active_result_and_protects_new_seed(self):
        self.start_seed()
        self.submit(1, 1)
        self.wait_started()
        first = self.submit(2, seed=SEED)
        self.submit(3)
        self.idle()
        result = self.submit(4)
        self.assertEqual(result.target_id, first.target_id)
        self.assertEqual(result.measurement_frame, 3)


if __name__ == "__main__":
    unittest.main()
