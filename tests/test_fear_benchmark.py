"""Check FEAR benchmark sampling, summaries, and timing boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fear_edge_tracker import parameters
from fear_edge_tracker.engines.onnx import OnnxEngine
from fear_edge_tracker.models import Models
from scripts import benchmark_fear


class FearBenchmarkTests(unittest.TestCase):
    def test_warmup_frames_are_run_but_excluded_from_summary(self):
        capture = Mock()
        capture.read.side_effect = [(True, frame) for frame in range(1, 6)]
        models = Mock()
        box = (0, 0, 10, 10)
        template = object()

        def track(frame, prediction, features):
            self.assertEqual(prediction, box)
            self.assertIs(features, template)
            models.last_track_timing = {
                field: frame * 1_000_000 for field in benchmark_fear.TIMING_FIELDS
            }
            return box, 0.5

        models.track.side_effect = track
        with (patch.object(parameters, "FEAR_BENCHMARK_WARMUP_FRAMES", 2),
              patch.object(parameters, "FEAR_BENCHMARK_MAX_FRAMES", 2)):
            cold, *warm = benchmark_fear.collect_samples(capture, models, template, box)

        self.assertEqual(cold["event"], "cold_search")
        self.assertEqual(cold["frame_index"], 1)
        self.assertEqual([sample["frame_index"] for sample in warm], [4, 5])
        self.assertEqual(models.track.call_count, 5)
        summary = benchmark_fear.summarize(warm)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["stages"]["inference"], {"median_ms": 4.5, "p95_ms": 4.95})

    def test_invalid_seed_existing_output_and_empty_summary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "seed.json"
            for seed in ({"frame_id": 1, "box": [0, 0, 1, 1]},
                         {"frame_id": 0, "box": [0, 0, -1, 1]},
                         {"frame_id": 0, "box": [0, 0, float("nan"), 1]}):
                with self.subTest(seed=seed):
                    path.write_text(json.dumps(seed), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        benchmark_fear.load_seed(path)
            with self.assertRaises(FileExistsError):
                benchmark_fear.benchmark(path, path, "onnx", path.parent, "test", path)
        with self.assertRaises(ValueError):
            benchmark_fear.summarize([])

    def test_native_call_is_nested_and_timing_is_off_by_default(self):
        runtime = OnnxEngine.__new__(OnnxEngine)
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="x"), SimpleNamespace(name="z")]
        size = parameters.FEAR_SCORE_SIZE
        session.run.return_value = (np.ones((1, 4, size, size)), np.zeros((1, 1, size, size)))
        runtime._sessions = {"fear_search": session}
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        box = (7, 7, 8, 8)
        template = np.zeros(1)
        with patch("fear_edge_tracker.models.ModelFactory._open_engine", return_value=runtime):
            untimed = Models(".", "onnx")
            timed = Models(".", "onnx", track_timing=True)

        with (patch.object(parameters, "FEAR_TRACK_TIMING", False),
              patch("fear_edge_tracker.models.perf_counter_ns") as track_clock,
              patch("fear_edge_tracker.engines.onnx.perf_counter_ns") as runtime_clock):
            expected = untimed.track(frame, box, template)
            self.assertIsNone(untimed.last_track_timing)
            track_clock.assert_not_called()
            runtime_clock.assert_not_called()
            track_clock.side_effect = [0, 10, 40, 50]
            runtime_clock.side_effect = [15, 35]
            self.assertEqual(timed.track(frame, box, template), expected)
        self.assertEqual(timed.last_track_timing, dict(
            engine="onnx", preprocess_ns=10, inference_ns=30,
            runtime_call_ns=20, postprocess_ns=10, track_total_ns=50,
        ))
