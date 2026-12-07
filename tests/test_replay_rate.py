"""Verify replay pacing, frame retention, and camera routing."""
from pathlib import Path
import unittest

import click
from unittest.mock import Mock, patch

from examples import video_debug, video_demo
from fear_edge_tracker import Detection, parameters
from fear_edge_tracker.models import Models


class ReplayRateTests(unittest.TestCase):
    def test_deadlines_preserve_cadence_and_rebase_on_overrun_or_pause(self):
        pacer = video_demo.ReplayPacer(4)

        self.assertEqual(pacer.wait_ms(0, .125), 125)
        self.assertEqual(pacer.wait_ms(.265625, .375), 125)
        self.assertEqual(pacer.wait_ms(.5, .875), 1)
        self.assertEqual(pacer.wait_ms(.875, 1), 125)
        pacer.reset()
        self.assertEqual(pacer.wait_ms(5, 5.125), 125)

    def test_retained_frames_keep_source_times_through_pause_and_step(self):
        for stride in (1, 2, 3, 4):
            with self.subTest(stride=stride):
                capture = Mock()
                capture.get.return_value = 30
                capture.grab.return_value = True
                capture.read.return_value = (True, object())
                tracker = Mock(worker_stalled=False)
                seed = dict(frame_id=0, class_id=3, box=[0, 0, 5, 5])
                keys = (ord(" "), ord("n"), -1, ord(" "), -1, ord("q"))
                with (
                    patch.object(parameters, "REPLAY_FRAME_STRIDE", stride),
                    patch.object(video_demo, "open_window"),
                    patch.object(video_demo, "show"),
                    patch.object(video_demo.cv2, "waitKey", side_effect=keys),
                ):
                    video_demo.replay(capture, tracker, 3, seed, None)
                calls = tracker.submit.call_args_list
                self.assertEqual([call.args[:2] for call in calls],
                                 [(frame, frame / 30) for frame in range(0, 4 * stride, stride)])
                self.assertEqual(tracker.wait_idle.call_count, 3)
                self.assertEqual(capture.grab.call_count, 3 * (stride - 1))
                self.assertTrue(all(call.kwargs["camera_pose"] is None for call in calls))

    def test_detector_picks_best_detection_of_requested_class(self):
        image = object()
        other = Detection((0, 0, 10, 10), 2, .99)
        weaker = Detection((12, 12, 10, 10), 3, .6)
        stronger = Detection((16, 16, 10, 10), 3, .8)
        models = Mock()
        models.detect.return_value = [other, weaker, stronger]
        self.assertIs(Models.find_target(models, image, 3), stronger)
        self.assertIsNone(Models.find_target(models, image, 4))

    def test_acquisition_skips_misses_and_replays_from_the_original_frame(self):
        frames = [object() for _ in range(7)]
        capture = Mock()
        capture.get.return_value = 30
        capture.read.side_effect = ((True, frame) for frame in frames)
        capture.grab.return_value = True
        detector = Mock()
        hit = Detection((16, 16, 10, 10), 3, .8)
        detector.find_target.side_effect = [None, None, hit]
        with patch.object(video_demo, "ModelFactory", return_value=lambda: detector) as factory:
            frame, seed = video_demo.find_replay_seed(capture, Path("models"), "onnx", 3)
        factory.assert_called_once_with(Path("models"), "onnx", graphs=("visdrone",))
        self.assertIs(frame, frames[2])
        self.assertEqual(seed["frame_id"], 2)
        detector.close.assert_called_once()
        tracker = Mock(worker_stalled=False)
        with (
            patch.object(parameters, "REPLAY_FRAME_STRIDE", 2),
            patch.object(video_demo, "open_window"),
            patch.object(video_demo, "show"),
            patch.object(video_demo.cv2, "waitKey", side_effect=[-1, ord("q")]),
        ):
            video_demo.replay(capture, tracker, 3, seed, None, initial_frame=frame)
        calls = tracker.submit.call_args_list
        self.assertEqual([call.args[:2] for call in calls], [(2, 2/30), (4, 4/30)])
        self.assertIs(calls[0].args[2], frame)
        self.assertEqual(calls[0].kwargs["seed"].box, hit.box)
        capture.grab.assert_called_once()

    def test_acquisition_reports_eof_and_closes_detector(self):
        capture = Mock()
        capture.read.side_effect = [(True, object()), (False, None)]
        detector = Mock()
        detector.find_target.return_value = None
        with patch.object(video_demo, "ModelFactory", return_value=lambda: detector):
            with self.assertRaisesRegex(click.ClickException, "no object of class 3"):
                video_demo.find_replay_seed(capture, Path("models"), "onnx", 3)
        detector.close.assert_called_once()

    def test_replay_submits_the_pose_prepared_for_each_frame(self):
        frame = object()
        capture = Mock()
        capture.get.return_value = 30
        capture.read.return_value = (True, frame)
        camera = Mock()
        poses = [("pose0", 0, 0.), ("pose1", 1, 1/30)]
        camera.prepare.side_effect = poses
        tracker = Mock(worker_stalled=False)
        seed = dict(frame_id=0, class_id=3, box=[0, 0, 5, 5])
        with (
            patch.object(video_demo, "open_window"),
            patch.object(video_demo, "show"),
            patch.object(video_demo.cv2, "waitKey", side_effect=[-1, ord("q")]),
        ):
            video_demo.replay(capture, tracker, 3, seed, None, camera_motion=camera)
        self.assertEqual([call.kwargs["camera_pose"] for call in tracker.submit.call_args_list], poses)
        first, second = camera.prepare.call_args_list
        self.assertEqual(first.args, (0, 0., frame, (0, 0, 5, 5)))
        self.assertTrue(first.kwargs["reseed"])
        self.assertEqual(second.args[:3], (1, 1/30, frame))
        self.assertFalse(second.kwargs["reseed"])

    def test_camera_modes_in_application_entrypoint(self):
        for debug, compensation in ((False, True), (True, True), (False, False), (True, False)):
            with self.subTest(debug=debug, compensation=compensation):
                options = dict(
                    video=Path("car1.mp4"), engine="onnx", debug=debug, models=None,
                    class_id=3, seed_path=Path("seed.json"), log_path=None,
                    camera_compensation=compensation,
                )
                with (
                    patch.object(video_demo.CliParser, "command", return_value=Mock(return_value=options)),
                    patch.object(video_demo.logger, "configure"),
                    patch.object(video_demo.cv2, "VideoCapture"),
                    patch.object(video_demo.cv2, "destroyAllWindows"),
                    patch.object(video_demo, "load_seed", return_value={"frame_id": 0}),
                    patch.object(video_demo, "ReplayCameraMotion") as prepared,
                    patch.object(video_demo, "TrackerCore") as production,
                    patch.object(video_debug, "DebugTracker") as debugger,
                    patch.object(video_demo, "replay"),
                    patch.object(video_debug, "replay_debug"),
                ):
                    video_demo.main()
                tracker = debugger if debug else production
                other = production if debug else debugger
                other.assert_not_called()
                self.assertFalse(tracker.call_args.kwargs["camera_compensation"])
                self.assertEqual(tracker.call_args.kwargs["prepared_camera_pose"], compensation)
                self.assertEqual(prepared.call_count, int(compensation))
