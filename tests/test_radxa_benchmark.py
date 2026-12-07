"""Check the first-100 Radxa benchmark protocol and summary."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fear_edge_tracker import parameters
from scripts import benchmark_fear_radxa as radxa
from scripts.benchmark_fear_radxa_kalman import KalmanSearch
from scripts.benchmark_fear_radxa_stabilized import StabilizedSearch


class RadxaBenchmarkTests(unittest.TestCase):
    def test_first_200_searches_use_fixed_seed_and_frame_aligned_annotations(self):
        frame_count = parameters.FEAR_RADXA_BENCHMARK_FRAMES
        frames = [object() for _ in range(frame_count)]
        boxes = [(index, 0, 10, 10) for index in range(frame_count)]
        capture = Mock()
        capture.read.side_effect = [(True, frame) for frame in frames]
        models = Mock()
        template = models.template.return_value

        def track(frame, seed, features):
            index = frames.index(frame)
            self.assertEqual(seed, boxes[0])
            self.assertIs(features, template)
            duration = 10_000_000 if index == 0 else 1_000_000
            models.last_track_timing = dict(preprocess_ns=duration, inference_ns=2*duration,
                                            postprocess_ns=duration, track_total_ns=4*duration)
            return (boxes[index] if index else (100, 0, 10, 10)), 0.9

        models.track.side_effect = track
        samples, overlaps = radxa.collect_samples(capture, models, boxes)
        models.template.assert_called_once_with(frames[0], boxes[0])
        self.assertEqual(capture.read.call_count, 200)
        self.assertEqual([call.args[0] for call in models.track.call_args_list], frames)
        self.assertEqual(overlaps, [0.0, *([1.0] * 199)])
        for sample in samples:
            self.assertEqual(sample["track_total_ns"], sum(sample[field] for field in (
                "preprocess_ns", "inference_ns", "postprocess_ns"
            )))
        output = io.StringIO()
        with (
            patch.object(radxa, "benchmark", return_value=(samples, overlaps)),
            patch.object(radxa.logger, "configure"),
            redirect_stdout(output),
        ):
            self.assertEqual(radxa.main(), 0)
        self.assertEqual(len(output.getvalue().splitlines()), 7)
        self.assertIn("frames 0–199", output.getvalue())
        self.assertIn("40.000 ms       4.000 ms", output.getvalue())
        self.assertIn("mean IoU 1.000", output.getvalue())
        self.assertIn("199/199 frames (100.0%)", output.getvalue())

    def test_rejects_missing_annotations_or_video_frames(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "car1.txt"
            path.write_text("0,0,10,10\n")
            with self.assertRaisesRegex(ValueError, "ground truth at frame 1"):
                radxa.load_annotations(path, 100)
            path.write_text("NaN,0,10,10\n")
            with self.assertRaisesRegex(ValueError, "ground-truth box at frame 0"):
                radxa.load_annotations(path, 100)
        capture = Mock()
        capture.read.side_effect = [(True, object()), (False, None)]
        models = Mock()
        models.track.return_value = ((0, 0, 10, 10), 0.9)
        models.last_track_timing = {}
        with self.assertRaisesRegex(ValueError, "Car1 frame 1"):
            radxa.collect_samples(capture, models, [(0, 0, 10, 10)] * 100)

    def test_stabilization_is_timed_before_search_and_included_in_total(self):
        frames = [object(), object()]
        seed = (0, 0, 10, 10)
        translated = (8, 4, 10, 10)
        capture = Mock()
        capture.read.side_effect = [(True, frame) for frame in frames]
        models = Mock()
        models.track.side_effect = [(seed, 0.9), (translated, 0.9)]
        models.last_track_timing = dict(preprocess_ns=5, inference_ns=8, postprocess_ns=3,
                                        track_total_ns=16)
        poses = Mock()
        poses.prepare.side_effect = [
            (np.eye(3), 0, 0),
            (np.array([[1., 0., 8.], [0., 1., 4.], [0., 0., 1.]]), 1, 1/30),
        ]
        with (
            patch("scripts.benchmark_fear_radxa_stabilized.ReplayCameraMotion", return_value=poses),
            patch.object(radxa, "perf_counter_ns", side_effect=[0, 11, 20, 33]) as clock,
        ):
            order = Mock()
            order.attach_mock(poses.prepare, "prepare")
            order.attach_mock(clock, "clock")
            order.attach_mock(models.track, "search")
            samples, overlaps = radxa.collect_samples(
                capture, models, [seed, translated], stabilize=StabilizedSearch(30),
            )

        self.assertEqual([call[0] for call in order.mock_calls],
                         ["clock", "prepare", "clock", "search"] * 2)
        self.assertEqual(poses.prepare.call_args.args, (1, 1/30, frames[1], seed))
        self.assertEqual(models.track.call_args.args[1], translated)
        self.assertEqual([sample["stabilization_ns"] for sample in samples], [11, 13])
        self.assertEqual([sample["track_total_ns"] for sample in samples], [27, 29])
        self.assertEqual(overlaps, [1., 1.])
        summary = radxa.format_summary(samples, overlaps, .5, stages=(radxa.STABILIZATION_STAGE, *radxa.STAGES))
        self.assertIn("Stabilization", summary)
        self.assertIn("1/1 frames (100.0%)", summary)

    def test_kalman_corrects_in_stabilized_coordinates_and_rejects_low_score(self):
        fps = 30
        seed = (10., 20., 10., 10.)
        translated_pose = np.eye(3)
        translated_pose[0, 2] = 40.
        good_box = (56., 20., 10., 10.)
        kalman = KalmanSearch(fps)
        reference = KalmanSearch(fps)
        for tracker in (kalman, reference):
            np.testing.assert_allclose(tracker.predict(0, seed, np.eye(3)), seed)
            np.testing.assert_allclose(tracker.predict(1, seed, translated_pose), (50., 20., 10., 10.))
            tracker.correct(good_box, parameters.TRACKER_SCORE, translated_pose)
            corrected = tracker.predict(2, seed, np.eye(3))
            self.assertGreater(corrected[0], seed[0])
            self.assertLess(corrected[0], good_box[0] - translated_pose[0, 2])
        kalman.correct((200., 20., 10., 10.), 0., np.eye(3))
        np.testing.assert_allclose(kalman.predict(3, seed, np.eye(3)),
                                   reference.predict(3, seed, np.eye(3)))

    def test_kalman_prediction_and_correction_are_both_included_in_total(self):
        box = (0, 0, 10, 10)
        capture = Mock()
        capture.read.return_value = (True, object())
        models = Mock()
        models.track.return_value = (box, .9)
        models.last_track_timing = dict(preprocess_ns=5, inference_ns=8, postprocess_ns=3, track_total_ns=16)
        kalman = Mock()
        kalman.predict.return_value = box
        with patch.object(radxa, "perf_counter_ns", side_effect=[0, 3, 4, 9, 30, 37]):
            samples, overlaps = radxa.collect_samples(
                capture, models, [box], stabilize=lambda *args: np.eye(3), kalman=kalman,
            )
        self.assertEqual(samples[0]["stabilization_ns"], 3)
        self.assertEqual(samples[0]["kalman_ns"], 12)
        self.assertEqual(samples[0]["track_total_ns"], 31)
        self.assertEqual(overlaps, [1.])
