"""YOLO handoff checks for small distractors and ambiguous detections."""
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fear_edge_tracker import Detection
from fear_edge_tracker.worker import InferenceResult, Job, JobMode, RecoveryResult, RecoveryTrace, detect


class RecoveryTests(unittest.TestCase):
    def decide(self, detections, *, motion=lambda box: box[0] >= 60, jump=False, detailed=True, appearance=.40):
        estimate = SimpleNamespace(accepts=motion)
        frame = SimpleNamespace(image=np.zeros((100, 140, 3), np.uint8), pose=np.eye(3), class_id=3)
        backend = SimpleNamespace(
            detect=lambda image: detections,
            template=lambda image, box: np.array([.56, .828]) if box[0] >= 60 else np.array([.60, .8]),
        )
        job = Job(2, frame, JobMode.DETECT, estimate, (60, 35, 27, 16), 1, 1, None, jump_recovery=jump, detailed=detailed)
        crop = dict(box=(0, 0, 140, 100), fallback=False, mode="primary")
        with patch("fear_edge_tracker.worker.recovery_regions", return_value=[crop]):
            return detect(backend, job, {1: np.array([1., 0.])}, appearance, .10)

    def test_rejects_small_off_motion_candidate(self):
        result = self.decide([Detection((20, 35, 17, 7), 3, .543)])
        self.assertIsNone(result.box)
        self.assertEqual(result.trace.candidates[0]["reason"], "off_motion_size_gate_failed")
        self.assertAlmostEqual(result.trace.candidates[0]["height_ratio"], 7/16)

    def test_motion_breaks_close_appearance_tie(self):
        car = Detection((65, 35, 39, 20), 3, .803)
        distractor = Detection((20, 35, 24, 10), 3, .453)
        result = self.decide([car, distractor])
        self.assertEqual(result.box, car.box)
        self.assertTrue(result.reset)
        self.assertEqual(result.trace.candidates[0]["reason"], "selected_motion_tiebreak")

    def test_tie_remains_when_motion_is_not_decisive(self):
        car = Detection((65, 35, 39, 20), 3, .803)
        distractor = Detection((20, 35, 24, 10), 3, .453)
        self.assertIsNone(self.decide([car, distractor], motion=lambda box: True).box)
        self.assertIsNone(self.decide([Detection(car.box, 3, .65), distractor]).box)
        self.assertIsNone(self.decide([car, distractor], jump=True).box)

    def test_lean_recovery_does_not_construct_candidate_records(self):
        car = Detection((65, 35, 39, 20), 3, .803)
        distractor = Detection((20, 35, 24, 10), 3, .453)
        with patch("fear_edge_tracker.worker.candidate_record") as record:
            result = self.decide([car, distractor], detailed=False)
        record.assert_not_called()
        self.assertEqual(result.box, car.box)
        self.assertTrue(result.reset)
        self.assertIsNone(result.trace)
        self.assertNotIn("candidates", result.to_record())

    def test_confidence_only_handoff_keeps_false_flags_on_the_wire(self):
        car = Detection((65, 35, 39, 20), 3, .99)
        result = self.decide([car], detailed=False, appearance=.95)
        self.assertEqual(result.box, car.box)
        self.assertIs(result.reset, False)
        self.assertIs(result.template, False)
        self.assertEqual(result.to_record(), {"box": car.box, "template": False, "reset": False})

    def test_no_match_preserves_optional_trace_fields(self):
        self.assertEqual(RecoveryResult(box=None).to_record(), {"box": None})
        result = RecoveryResult(box=None, trace=RecoveryTrace(None, [], []))
        self.assertEqual(result.to_record(), {
            "box": None, "search_crop": None, "search_crops": [], "candidates": [],
        })


    def test_result_round_trips_without_flattening_optional_fields(self):
        result = InferenceResult(
            box=(65., 35., 39., 20.), score=0., template=False,
            fear_timing={"engine": "onnx", "template_refresh_ns": None},
        )
        received = pickle.loads(pickle.dumps(result))
        received.diagnostics["reason"] = "low_confidence"
        self.assertIsInstance(received, InferenceResult)
        self.assertEqual(received.to_record(), {
            "box": (65., 35., 39., 20.), "score": 0., "template": False,
            "fear_timing": {"engine": "onnx", "template_refresh_ns": None},
            "reason": "low_confidence",
        })
        self.assertNotIn("reason", result.to_record())
