"""Verify replay pacing, frame retention, and camera routing."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from examples import video_debug, video_demo
from fear_edge_tracker import parameters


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
                keys = (ord("n"), -1, ord(" "), -1, ord("q"))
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
                self.assertTrue(all("camera_pose" not in call.kwargs for call in calls))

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
                    patch.object(video_debug, "ReplayCameraMotion") as prepared,
                    patch.object(video_demo, "TrackerCore") as production,
                    patch.object(video_debug, "DebugTracker") as debugger,
                    patch.object(video_demo, "replay"),
                    patch.object(video_debug, "replay_debug"),
                ):
                    video_demo.main()
                tracker = debugger if debug else production
                other = production if debug else debugger
                other.assert_not_called()
                self.assertEqual(tracker.call_args.kwargs["camera_compensation"], compensation)
                self.assertEqual(tracker.call_args.kwargs.get("prepared_camera_pose", False), debug and compensation)
                self.assertEqual(prepared.call_count, int(debug and compensation))
