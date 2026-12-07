import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fear_edge_tracker import Detection, EdgeLog, EdgeTracker, Status, parameters
from fear_edge_tracker.camera import ReplayCameraMotion

SEED = Detection((12, 12, 8, 8), 3)
FEAR_ERROR_MODE = 15


class FakeModels:
    def template(self, image, box):
        if image[0, 0, 0] in (13, 14):
            return np.array([1., 0., 0., 0.])
        return np.ones(4)

    def track(self, image, prediction, template):
        mode = image[0, 0, 0]
        if mode == 1:
            time.sleep(.15)
        if mode in (2, 14):
            return (40, 40, 8, 8), .99
        if mode == 3:
            return prediction, .1
        if mode in (7, 8):
            x, y, w, h = prediction
            return (x+int(mode)-5, y, w, h), .85
        if mode == 5:
            x, y, w, h = prediction
            return (x+.75*w, y, w, h), .99
        if mode == 11:
            return None, .99
        if mode == FEAR_ERROR_MODE:
            raise RuntimeError("test FEAR failure")
        return prediction, .99

    def detect(self, image):
        if image[0, 0, 0] == 9:
            return []
        if image[0, 0, 0] == 10:
            self._hint_attempts = getattr(self, "_hint_attempts", 0) + 1
            if self._hint_attempts == 1:
                return []
        if image[0, 0, 0] == 6:
            cutoff = 20 * (parameters.RECOVERY_MIN_CROP_SCALE + parameters.RECOVERY_RETRY_CROP_SCALE) / 2 + 5
            if image.shape[1] < cutoff:
                return [Detection((image.shape[1]-8, 8, 8, 20), 3)]
            return [Detection((12, 12, 20, 20), 3)]
        return [Detection((4, 4, 8, 8), 3)]


class ReplayCameraMotionTests(unittest.TestCase):
    def test_hold_rebase_and_reseed(self):
        emit = Mock()
        camera = ReplayCameraMotion(emit)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        delta = np.eye(3)
        delta[0, 2] = 5
        with patch("fear_edge_tracker.camera.fit", side_effect=[(None, 0), (delta, 20), (delta, 20)]) as fit:
            self.assertEqual(camera.prepare(0, 0, image, None)[1:], (0, 0))
            self.assertEqual(camera.prepare(2, .06, image, None)[1:], (0, 0))
            pose = camera.prepare(4, .12, image, None)
            self.assertEqual(pose[1:], (4, .12))
            self.assertEqual(pose[0][0, 2], 5)
            self.assertEqual(camera.prepare(12, .40, image, None)[1:], (4, .12))
            self.assertEqual(camera.prepare(14, .46, image, None)[0][0, 2], 10)
            reset = camera.prepare(16, .52, image, SEED.box, reseed=True)
            self.assertEqual(reset[1:], (16, .52))
            np.testing.assert_array_equal(reset[0], np.eye(3))
            self.assertEqual(fit.call_count, 3)


class EdgeTests(unittest.TestCase):
    def setUp(self):
        setting = patch.object(parameters, "LOW_FEAR_SCORE_TRIGGERS_YOLO", True)
        setting.start()
        self.addCleanup(setting.stop)
        self.now = 0.
        self.edge = EdgeTracker(FakeModels, tracker_score=.90, clock=lambda: self.now, diagnostics=True)
        self.addCleanup(self.edge.close)
        self.assertTrue(self.edge.wait_ready(5), self.edge.last_error)

    def submit(self, index, mode=0, seed=None, capture=None, debug=False, size=64):
        frame = np.full((size, size, 3), mode, np.uint8)
        return self.edge.submit(index, index/30 if capture is None else capture, frame, seed=seed, debug=debug)

    def idle(self):
        self.assertTrue(self.edge.wait_idle(2), self.edge.last_error)

    def start_seed(self):
        self.assertIs(self.submit(0, seed=SEED).status, Status.ACQUIRING)
        self.idle()

    def test_output_fps_uses_wall_clock_and_recent_results(self):
        self.assertIsNone(self.submit(0).output_fps)
        self.assertIsNone(self.submit(1).output_fps)
        self.now = .2
        self.assertAlmostEqual(self.submit(2).output_fps, 10.)
        for index in range(3, parameters.OUTPUT_FPS_SAMPLE_COUNT + 3):
            self.now += .05
            output = self.submit(index).output_fps
        self.assertAlmostEqual(output, 20.)

    def test_kalman_fps_counts_only_published_estimates(self):
        self.start_seed()
        self.now = .1
        first = self.submit(1)
        self.assertAlmostEqual(first.output_fps, 10.)
        self.assertIsNone(first.kalman_fps)
        self.now = .15
        self.assertAlmostEqual(self.submit(2).kalman_fps, 20.)
        self.edge.reset_selection()
        self.now = .2
        self.assertIsNone(self.submit(3).kalman_fps)
        self.submit(4, seed=SEED)
        self.idle()
        self.now = .3
        self.assertIsNone(self.submit(5).kalman_fps)

    def test_delayed_measurement_and_latest_pending_frame(self):
        self.start_seed()
        self.assertEqual(self.submit(1, 1).measurement_frame, 0)
        self.wait_started()
        for frame in range(2, 8):
            self.assertEqual(self.submit(frame).measurement_frame, 0)
        self.idle()
        self.assertEqual(self.submit(8).measurement_frame, 7)

    def test_delayed_measurement_uses_the_pose_attached_at_submission(self):
        self.start_seed()
        source_pose = np.eye(3)
        source_pose[0, 2] = 5
        newer_pose = np.eye(3)
        newer_pose[0, 2] = 15
        camera = Mock()
        camera.pose.return_value = (source_pose, 0, 0.)
        with patch.object(self.edge, "_camera", camera):
            self.submit(1, mode=1)
            camera.pose.return_value = (newer_pose, 1, 1/30)
            self.idle()
            result = self.submit(2)
            self.idle()
        self.assertEqual(result.measurement_frame, 1)
        np.testing.assert_allclose(result.box, (27, 12, 8, 8))

    def test_recovery_requires_two_fresh_confirmations(self):
        self.start_seed()
        self.submit(1, 3)
        self.idle()
        self.assertIs(self.submit(2).status, Status.LOST)
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "detector_correction")
        self.assertIs(self.submit(3).status, Status.LOST)
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "confirmation_pending")
        self.assertIs(self.submit(4, 3).status, Status.LOST)
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "low_score_or_invalid")
        for frame in (5, 6, 7):
            self.assertIs(self.submit(frame).status, Status.LOST)
            self.idle()
        self.assertIs(self.submit(8).status, Status.TRACKING)

    def wait_started(self):
        deadline = time.monotonic() + 2
        while self.edge._started is None and time.monotonic() < deadline:
            time.sleep(.002)
        self.assertIsNotNone(self.edge._started)

    def test_freshness_is_strict(self):
        self.start_seed()
        self.submit(1, 1)
        self.wait_started()
        self.assertIs(self.submit(2, capture=.40).status, Status.TRACKING)
        self.assertIs(self.submit(3, capture=.40001).status, Status.LOST)

    def test_debug_reports_exact_loss_and_detector_handoff(self):
        self.start_seed()
        frame = self.submit(1, 3, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, 2/30)
        self.assertIs(frame.status, Status.TRACKING)
        self.assertIs(snapshot["result"].status, Status.LOST)
        self.assertEqual(snapshot["loss"]["reason"], "low_confidence")
        self.assertLess(snapshot["decision"]["score"], snapshot["decision"]["score_threshold"])
        self.assertEqual(snapshot["next_operation"], "detect")
        self.assertTrue(snapshot["previews"])
        next_frame = self.submit(2, debug=True)
        self.idle()
        self.assertIsNone(self.edge.debug_snapshot(frame, 2/30))
        recovered = self.edge.debug_snapshot(next_frame, 3/30)
        outcome = recovered["decision"]
        self.assertTrue(outcome["reset"])
        self.assertIs(recovered["result"].status, Status.LOST)
        np.testing.assert_allclose(recovered["result"].box, outcome["box"])
        self.assertEqual(outcome["decision"], "detector_correction")
        self.assertEqual(outcome["search_crops"][0]["box"], snapshot["previews"][0])
        self.assertEqual(outcome["candidates"][0]["reason"], "selected")

    def test_tracking_accepts_confident_fear_without_geometry_gates(self):
        self.start_seed()
        frame = self.submit(1, 2, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, 2/30)
        self.assertIs(snapshot["result"].status, Status.TRACKING)
        self.assertEqual(snapshot["decision"]["decision"], "accepted")
        self.assertEqual(snapshot["decision"]["prediction_iou"], 0.)
        self.assertGreater(snapshot["decision"]["motion_distance"], parameters.MOTION_GATE)
        frame = self.submit(2, 3, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, 3/30)
        self.assertIs(snapshot["result"].status, Status.LOST)
        self.assertEqual(snapshot["decision"]["reason"], "low_confidence")
        self.assertEqual(snapshot["next_operation"], "detect")

    def test_recovery_retries_clipped_candidate_and_checks_confirmation_overlap(self):
        self.submit(0, seed=Detection((80, 80, 20, 20), 3), size=320)
        self.idle()
        self.submit(1, 11, size=320)
        self.idle()
        self.assertIs(self.submit(2, 11, size=320).status, Status.COASTING)
        self.idle()
        self.assertIs(self.submit(3, 6, size=320).status, Status.LOST)
        self.idle()
        decision = self.edge.last_decision
        self.assertEqual([crop["mode"] for crop in decision["search_crops"]], ["primary", "expanded"])
        self.assertEqual(decision["candidates"][0]["reason"], "clipped_candidate")
        self.assertEqual(decision["decision"], "detector_correction")
        self.submit(4, 5, size=320)
        self.idle()
        self.assertEqual(self.edge.last_decision["reason"], "recovery_iou_low")

    def test_two_weak_fear_boxes_guide_yolo_without_correcting_kalman(self):
        self.submit(0, seed=SEED, size=256)
        self.idle()
        with patch.object(parameters, "LOW_FEAR_SCORE_TRIGGERS_YOLO", False):
            first = self.submit(1, 7, debug=True, size=256)
            self.idle()
            snapshot = self.edge.debug_snapshot(first, 2/30)
            self.assertNotIn("recovery_hint_qualified", snapshot["decision"])
            self.assertIs(snapshot["result"].status, Status.COASTING)
            second = self.submit(2, 8, debug=True, size=256)
            self.idle()
        snapshot = self.edge.debug_snapshot(second, 3/30)
        self.assertTrue(snapshot["decision"]["recovery_hint_qualified"])
        self.assertEqual(snapshot["result"].measurement_frame, 0)
        self.assertIs(snapshot["result"].status, Status.LOST)
        self.submit(3, 10, size=256)
        self.idle()
        detail = self.edge.last_decision
        self.assertEqual([crop["mode"] for crop in detail["search_crops"]], ["primary", "weak_fear_hint"])
        self.assertEqual(detail["decision"], "detector_correction")

    def test_low_score_search_uses_fear_box_and_observed_velocity(self):
        self.submit(0, seed=SEED, size=256)
        self.idle()
        self.submit(1, size=256)
        self.idle()
        sample = self.submit(2, 7, debug=True, size=256)
        self.idle()
        snapshot = self.edge.debug_snapshot(sample, 3/30)
        crop = snapshot["preview_crops"][0]
        repeated = self.edge.debug_snapshot(sample, 3/30)
        self.assertEqual(repeated["preview_crops"], snapshot["preview_crops"])
        self.assertEqual(crop["mode"], "fear_low_score")
        self.assertEqual(crop["motion"][0], (18., 16.))
        self.assertGreater(crop["motion"][1][0], crop["motion"][0][0])
        np.testing.assert_allclose(crop["velocity_px_per_s"], (60., 0.))
        self.assertEqual(snapshot["result"].measurement_frame, 1)
        self.submit(3, 9, size=256)
        self.idle()
        attempted = self.edge.last_decision["search_crops"]
        self.assertEqual([region["mode"] for region in attempted], ["fear_low_score", "primary"])
        self.assertEqual(attempted[0]["box"], crop["box"])

    def test_jump_guard_requires_both_signals(self):
        for mode in (2, 13):
            with self.subTest(mode=mode):
                self.edge.reset_selection()
                offset = mode*10
                self.submit(offset, seed=SEED)
                self.idle()
                for index in (offset+1, offset+2, offset+3):
                    self.submit(index, mode if index == offset+3 else 0)
                    self.idle()
                self.assertEqual(self.edge.last_decision["decision"], "accepted")

    def test_jump_recovery_holds_last_good_anchor_after_miss(self):
        self.start_seed()
        for index in (1, 2):
            self.submit(index)
            self.idle()
        frame = self.submit(3, 14, debug=True)
        self.idle()
        snapshot = self.edge.debug_snapshot(frame, 4/30)
        self.assertEqual(snapshot["loss"]["reason"], "tracker_jump")
        self.assertEqual(snapshot["result"].measurement_frame, 2)
        self.assertEqual(self.edge._trusted, 3)
        self.assertEqual(snapshot["preview_crops"][0]["motion"][0], (16., 16.))
        self.submit(4, 9)
        self.idle()
        self.assertEqual(self.edge.last_decision["decision"], "no_match")
        self.submit(5, 9)
        self.idle()
        self.assertEqual(self.edge.last_decision["engine"], "detect")
        self.assertEqual(self.edge.last_decision["decision"], "no_match")
        self.submit(6)
        self.idle()
        detail = self.edge.last_decision
        self.assertEqual(detail["search_crops"][0]["mode"], "tracker_jump")
        self.assertEqual(detail["search_crops"][0]["motion"][0], (16., 16.))
        self.assertEqual(detail["decision"], "detector_correction")
        self.submit(7)
        self.idle()
        self.assertEqual(self.edge.last_decision["engine"], "track")
        self.assertEqual(self.edge.last_decision["decision"], "confirmation_pending")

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
        self.assertIs(self.submit(2).status, Status.TRACKING)
        self.now = 10.
        self.assertIs(self.submit(3).status, Status.STALLED)
        self.edge.restart_worker()
        self.assertTrue(self.edge.wait_ready(5), self.edge.last_error)
        self.assertIsNone(self.submit(4).box)
        self.submit(5, seed=SEED)
        self.idle()
        self.assertIs(self.submit(6).status, Status.TRACKING)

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


class ProductionDiagnosticsTests(unittest.TestCase):
    def test_lean_and_detailed_tracking_make_the_same_decisions(self):
        from fear_edge_tracker.debug.session import DebugTracker
        from fear_edge_tracker.edge import TrackerCore

        outcomes = []
        for tracker_cls, detailed in ((TrackerCore, False), (TrackerCore, True), (DebugTracker, True)):
            with tracker_cls(FakeModels, camera_compensation=False, diagnostics=detailed,
                             tracker_score=.90) as tracker:
                self.assertTrue(tracker.wait_ready(5))
                decisions = []
                for index, mode in enumerate((0, 3, 9, 9, 0, 0, 0, 0)):
                    image = np.full((64, 64, 3), mode, dtype=np.uint8)
                    result = tracker.submit(index, index / 30, image, seed=SEED if index == 0 else None)
                    self.assertTrue(tracker.wait_idle(5))
                    detail = tracker.last_decision
                    decisions.append((result.box, result.status, result.measurement_frame,
                                      detail["engine"], detail["decision"]))
                    if detail["engine"] == "detect":
                        self.assertEqual("candidates" in detail, detailed)
                outcomes.append(decisions)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])
        self.assertEqual([item[-2:] for item in outcomes[0][2:6]], [
            ("detect", "no_match"), ("detect", "no_match"),
            ("detect", "detector_correction"), ("track", "confirmation_pending"),
        ])

    def test_typed_track_response_preserves_decision_and_log_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "replay.jsonl"
            decisions = []
            with EdgeLog(path) as log, EdgeTracker(FakeModels, camera_compensation=False, log=log) as tracker:
                self.assertTrue(tracker.wait_ready(5))
                for index, mode in enumerate((0, 0, 11, FEAR_ERROR_MODE)):
                    image = np.full((64, 64, 3), mode, dtype=np.uint8)
                    tracker.submit(index, index / 30, image, seed=SEED if index == 0 else None)
                    self.assertTrue(tracker.wait_idle(5))
                    decisions.append(tracker.last_decision)
                self.assertEqual(tracker.last_error, "RuntimeError: test FEAR failure")

            _, accepted, invalid, failed = decisions
            self.assertEqual(accepted["decision"], "accepted")
            self.assertIs(type(accepted["decision"]), str)
            self.assertIs(type(accepted["engine"]), str)
            self.assertEqual(accepted["engine"], "track")
            self.assertEqual(accepted["score"], .99)
            self.assertAlmostEqual(accepted["appearance"], 1.)
            self.assertEqual(accepted["prediction_iou"], 1.)
            self.assertEqual(invalid["reason"], "invalid_box")
            self.assertEqual(invalid["rejections"], 1)
            self.assertEqual(failed["reason"], "inference_error")
            self.assertEqual(failed["rejections"], 2)
            self.assertNotIn("score", failed)
            self.assertNotIn("appearance", failed)

            rows = [json.loads(line) for line in path.read_text().splitlines()]
            logged = [row for row in rows if row["event"] == "measurement_decision"]
            self.assertEqual(len(logged), len(decisions))
            for detail, row in zip(decisions, logged, strict=True):
                expected = json.loads(json.dumps(detail))
                self.assertEqual({key: row[key] for key in expected}, expected)

    def test_production_skips_publication_serialization_and_motion_diagnostics(self):
        from fear_edge_tracker.edge import TrackerCore

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        with (
            patch("fear_edge_tracker.edge.publication_record") as serialized,
            patch("fear_edge_tracker.edge.Estimate.distance_squared") as distance,
            TrackerCore(FakeModels, camera_compensation=False) as tracker,
        ):
            self.assertTrue(tracker.wait_ready(5))
            tracker.submit(0, 0, frame, seed=SEED)
            self.assertTrue(tracker.wait_idle(5))
            tracker.submit(1, 1/30, frame)
            self.assertTrue(tracker.wait_idle(5))
            self.assertEqual(tracker.last_decision["decision"], "accepted")
        serialized.assert_not_called()
        distance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
