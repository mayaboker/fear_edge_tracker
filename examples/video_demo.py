"""Interactive recorded-video tracking and diagnostics."""
from contextlib import ExitStack
from itertools import count
import json
from math import ceil, isfinite
from os import getenv
from pathlib import Path
import sys
from time import monotonic

import click
import cv2
from loguru import logger

from fear_edge_tracker import Detection, Status, parameters
from fear_edge_tracker.edge import TrackerCore
from fear_edge_tracker.models import ModelFactory
from fear_edge_tracker.replay_camera import ReplayCameraMotion

LOGGING_CONFIG = {
    "handlers": [
        {
            "sink": sys.stdout,
            "level": 0,
            "filter": {"": "INFO", "fear_edge_tracker": "INFO"},
            "diagnose": False,
        },
    ],
}
WINDOW = "FEAR Edge Tracker"
ENGINE_LABELS = {"onnx": "ONNX CPU", "rknn": "RKNN NPU", "rknn-sim": "RKNN Simulator"}
FEAR_COLOR = (0, 165, 255)
ESTIMATE_COLOR = (0, 0, 255)
YOLO_COLOR = (255, 0, 255)
REJECTED_COLOR = (160, 160, 160)
HANDOFF_COLOR = (255, 255, 0)
MOTION_COLOR = (0, 255, 255)
PAUSED_POLL_MS = 30
MILLISECONDS_PER_SECOND = 1000


class CliParser:
    @staticmethod
    def command():
        @click.command()
        @click.argument("video", type=click.Path(exists=True, path_type=Path))
        @click.option("--models", type=click.Path(path_type=Path))
        @click.option("--engine", type=click.Choice(["onnx", "rknn", "rknn-sim"]), default=parameters.DEFAULT_ENGINE)
        @click.option("--class-id", type=click.IntRange(0, parameters.DETECTOR_CLASS_COUNT-1), default=3)
        @click.option("--seed", "seed_path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
                      help="JSON seed or comma-separated text annotation starting at frame zero.")
        @click.option("--log", "log_path", type=click.Path(path_type=Path))
        @click.option("--camera-compensation", is_flag=True, default=parameters.CAMERA_COMPENSATION)
        @click.option("--debug", is_flag=True, help="Pause on the exact frame that loses tracking.")
        def parse(**options):
            return options

        return parse


def scenario_title(video, engine, debug):
    mode = "Debug" if debug else "Replay"
    connection = " over SSH" if getenv("SSH_CONNECTION") else ""
    return f"{WINDOW} | {video.stem} | {mode}{connection} | {ENGINE_LABELS[engine]}"


def open_window(title):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(WINDOW, title)


def draw_box(image, box, color, thickness=2):
    if box is not None and len(box) == 4 and all(isfinite(value) for value in box):
        x, y, w, h = map(round, box)
        cv2.rectangle(image, (x, y), (x+w, y+h), color, thickness)


class ReplayInput:
    """Read retained source frames without offering skipped frames to the tracker."""

    def __init__(self, capture, seed, initial_frame=None):
        self.capture = capture
        self.source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.
        self.stride = parameters.REPLAY_FRAME_STRIDE
        if type(self.stride) is not int or self.stride not in (1, 2, 3, 4):
            raise click.ClickException("REPLAY_FRAME_STRIDE must be an integer from 1 to 4")
        self.input_fps = self.source_fps/self.stride
        seed_frame = seed["frame_id"] if seed is not None else 0
        self.next_id = seed_frame % self.stride
        self._position = 0
        if initial_frame is not None:
            self.next_id = seed_frame
            self._position = seed_frame + 1
        self._initial_frame = initial_frame

    def read(self):
        frame_id = self.next_id
        if self._initial_frame is not None:
            image, self._initial_frame = self._initial_frame, None
        else:
            while self._position < frame_id:
                if not self.capture.grab():
                    return None
                self._position += 1
            ok, image = self.capture.read()
            if not ok:
                return None
            self._position += 1
        self.next_id += self.stride
        return frame_id, image


class ReplayPacer:
    def __init__(self, input_fps):
        self._period = 1 / input_fps
        self._deadline = None

    def reset(self):
        self._deadline = None

    def wait_ms(self, started, finished):
        previous = started if self._deadline is None else self._deadline
        deadline = previous + self._period
        self._deadline = max(deadline, finished)
        return max(1, ceil((deadline - finished) * MILLISECONDS_PER_SECOND))


def status_line(frame_id, fps, status, reason="", score=None, *, output_fps=None, kalman_fps=None, input_fps=None):
    reason = reason.replace("_", " ")
    confidence = f"{score:.3f}" if score is not None and isfinite(score) else "-"
    actual = f"{output_fps:.2f}" if output_fps is not None else "-"
    kalman = f"{kalman_fps:.2f}" if kalman_fps is not None else "-"
    rate = fps if input_fps is None else input_fps
    return (f"Frame {frame_id:5d}  |  Source FPS {fps:6.2f}  |  Input FPS {rate:6.2f}  |  Output FPS {actual:>6}"
            f"  |  Kalman FPS {kalman:>6}  |  FEAR {confidence:>5}  |  {reason:28s}  |  {status}")


def visible_fear_box(decision):
    score = decision.get("score")
    threshold = decision.get("score_threshold", parameters.TRACKER_SCORE)
    if score is not None and isfinite(score) and score >= threshold:
        return decision.get("box")
    return None


def show(image, result, decision, fps, *, tracker_decision=None, input_fps=None):
    display = image.copy()
    reason, score = "", None
    if decision is not None and (decision["target_id"], decision["frame_id"]) == (result.target_id, result.frame_id):
        if decision["engine"] == "detect":
            draw_detections(display, decision)
        reason = decision["decision"]
    if (tracker_decision is not None and tracker_decision["target_id"] == result.target_id
            and tracker_decision["frame_id"] <= result.frame_id):
        tracker_frame = tracker_decision["frame_id"]
        box = visible_fear_box(tracker_decision)
        draw_box(display, box, FEAR_COLOR)
        if box is not None:
            label(display, f"FEAR box from frame {tracker_frame}", (14, 49), FEAR_COLOR)
        if tracker_frame == result.frame_id:
            score = tracker_decision.get("score")
    draw_box(display, result.box, ESTIMATE_COLOR)
    label(display, status_line(result.frame_id, fps, result.status, reason, score, output_fps=result.output_fps,
                               kalman_fps=result.kalman_fps, input_fps=input_fps), (14, 28))
    cv2.imshow(WINDOW, display)


def label(image, text, position, color=(255, 255, 255)):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)


def draw_recovery_crop(image, crop, *, preview=False):
    box = crop["box"]
    if preview:
        dashed_box(image, box, YOLO_COLOR)
    else:
        draw_box(image, box, YOLO_COLOR)
    x, y, w, h = box
    name = crop["mode"].replace("_", " ")
    label(image, f"{name} {w} x {h} px", (x, max(14, y-4)), YOLO_COLOR)
    start, end = (tuple(map(round, point)) for point in crop["motion"])
    if start != end:
        cv2.arrowedLine(image, start, end, MOTION_COLOR, 2, tipLength=.35)


def draw_detections(image, decision):
    for crop in decision.get("search_crops", ()):
        draw_recovery_crop(image, crop)
    # Draw the selected candidate last when class hypotheses overlap.
    candidates = sorted(decision.get("candidates", ()), key=lambda item: item["reason"].startswith("selected"))
    for item in candidates:
        selected = item["reason"].startswith("selected")
        color = HANDOFF_COLOR if selected else REJECTED_COLOR
        box = item["box"]
        draw_box(image, box, color, thickness=4 if selected else 2)
        caption = f"Class {item['class_id']}  {item['score']:.2f}  {item['reason'].replace('_', ' ')}"
        label(image, caption, (round(box[0]), max(14, round(box[1])-4)), color)


def dashed_box(image, box, color):
    x, y, w, h = map(round, box)
    for offset in range(0, w, 12):
        right = x + min(offset + 6, w)
        for edge_y in (y, y+h):
            cv2.line(image, (x+offset, edge_y), (right, edge_y), color, 2)
    for offset in range(0, h, 12):
        bottom = y + min(offset + 6, h)
        for edge_x in (x, x+w):
            cv2.line(image, (edge_x, y+offset), (edge_x, bottom), color, 2)


def find_replay_seed(capture, directory, engine, class_id):
    logger.info("Starting YOLO search for class {}", class_id)
    detector = ModelFactory(directory, engine, graphs=("visdrone",))()
    try:
        for frame_id in count():
            ok, image = capture.read()
            if not ok:
                if frame_id == 0:
                    raise click.ClickException("Could not read the first video frame")
                raise click.ClickException(f"YOLO found no object of class {class_id} in the video")
            candidate = detector.find_target(image, class_id)
            if candidate is not None:
                logger.info("YOLO selected class {} at frame {} with confidence {:.3f}",
                            class_id, frame_id, candidate.score)
                return image, dict(frame_id=frame_id, box=candidate.box, class_id=class_id)
    finally:
        detector.close()


def replay(capture, tracker, class_id, saved_seed, log, *, initial_frame=None, title=WINDOW, camera_motion=None):
    source = ReplayInput(capture, saved_seed, initial_frame)
    fps = source.source_fps
    pacer = ReplayPacer(source.input_fps)
    paused, step, reseed = saved_seed is None, False, saved_seed is None
    image = result = None
    open_window(title)
    while True:
        start = monotonic()
        if image is None or not paused or step or reseed:
            stepping = step
            if stepping:
                tracker.wait_idle()
            retained = source.read()
            if retained is None:
                return
            frame_id, image = retained
            seed = None
            if saved_seed is not None and frame_id == saved_seed["frame_id"]:
                seed = Detection(tuple(saved_seed["box"]), saved_seed["class_id"])
            if reseed:
                box = cv2.selectROI(WINDOW, image, showCrosshair=True, fromCenter=False)
                if min(box[2:]) <= 0:
                    return
                seed = Detection(tuple(box), class_id)
                reseed = False
            if seed is not None:
                pacer.reset()
            capture_time = frame_id / fps
            camera_pose = None
            if camera_motion is not None:
                mask = seed.box if seed is not None else result.box if result is not None else None
                camera_pose = camera_motion.prepare(frame_id, capture_time, image, mask, reseed=seed is not None)
            result = tracker.submit(frame_id, capture_time, image, seed=seed, camera_pose=camera_pose)
            if stepping or seed is not None:
                tracker.wait_idle()
            step = False
        if tracker.worker_stalled:
            tracker.restart_worker()
            if not tracker.wait_ready():
                raise RuntimeError(tracker.last_error or "Replacement worker did not become ready")
            paused, reseed = True, True
        show(image, result, tracker.last_decision, fps, tracker_decision=tracker.last_tracker_decision,
             input_fps=source.input_fps)
        if paused:
            pacer.reset()
        delay = PAUSED_POLL_MS if paused else pacer.wait_ms(start, monotonic())
        key = cv2.waitKey(delay) & 255
        if key in (ord("q"), 27):
            return
        if key == ord(" "):
            paused = not paused
            if paused:
                tracker.drop_pending()
            if log:
                log.emit("debug_paused" if paused else "debug_resumed")
        if key == ord("n") and paused:
            step = True
            if log:
                log.emit("debug_step")
        if key == ord("r") and paused:
            tracker.drop_pending()
            reseed = True


def load_seed(path, class_id):
    if path is None:
        return None
    try:
        if path.suffix.lower() == ".txt":
            with path.open(encoding="utf-8") as annotations:
                box = tuple(float(value) for value in annotations.readline().split(","))
            if len(box) != 4 or not all(isfinite(value) for value in box) or min(box[2:]) <= 0:
                raise ValueError("expected x,y,width,height with positive dimensions on the first line")
            return dict(frame_id=0, box=box, class_id=class_id)
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise click.ClickException(f"Could not read seed {path}: {error}") from error


def main():
    options = CliParser.command()(standalone_mode=False)
    if not isinstance(options, dict):
        return
    logger.configure(**LOGGING_CONFIG)
    video, engine = options["video"], options["engine"]
    title = scenario_title(video, engine, options["debug"])
    models = options["models"] or Path("models") / ("onnx" if engine == "rknn-sim" else engine)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise click.ClickException(f"Could not open {video}")
    try:
        class_id = options["class_id"]
        saved_seed = load_seed(options["seed_path"], class_id)
        initial_frame = None
        if not options["debug"] and saved_seed is None:
            initial_frame, saved_seed = find_replay_seed(capture, models, engine, class_id)
        with ExitStack() as stack:
            log = None
            if options["log_path"]:
                from fear_edge_tracker.telemetry.jsonl import EdgeLog

                log = stack.enter_context(EdgeLog(options["log_path"]))
            startup = parameters.RKNN_SIM_STARTUP_SECONDS if engine == "rknn-sim" else parameters.STALL_SECONDS
            camera_motion = None
            if options["camera_compensation"]:
                camera_motion = ReplayCameraMotion(log.emit if log is not None else None)
            tracker_options = dict(log=log, startup_seconds=startup,
                                   recovery_crop_scale=parameters.REPLAY_FRAME_STRIDE,
                                   camera_compensation=False, prepared_camera_pose=camera_motion is not None)
            factory = ModelFactory(models, engine)
            if options["debug"]:
                if __package__:
                    from . import video_debug
                else:
                    import video_debug
                tracker = stack.enter_context(video_debug.DebugTracker(factory, **tracker_options))
                if not tracker.wait_ready():
                    raise click.ClickException(tracker.last_error or "Inference worker did not become ready")
                video_debug.replay_debug(capture, tracker, class_id, saved_seed, log,
                                         title=title, camera_motion=camera_motion)
            else:
                tracker = stack.enter_context(TrackerCore(factory, **tracker_options))
                if not tracker.wait_ready():
                    raise click.ClickException(tracker.last_error or "Inference worker did not become ready")
                replay(capture, tracker, class_id, saved_seed, log, initial_frame=initial_frame,
                       title=title, camera_motion=camera_motion)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
