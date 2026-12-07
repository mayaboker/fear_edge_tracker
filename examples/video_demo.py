"""Interactive recorded-video tracking and diagnostics."""
from collections import deque
from contextlib import ExitStack
import json
from math import ceil, isfinite
from os import getenv
from pathlib import Path
import sys
from time import monotonic

import click
import cv2
from loguru import logger

from fear_edge_tracker import Detection, EdgeLog, EdgeTracker, Status, parameters
from fear_edge_tracker.camera import ReplayCameraMotion
from fear_edge_tracker.models import ModelFactory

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
UI_POLL_MS = 10
PAUSED_POLL_MS = 30
MILLISECONDS_PER_SECOND = 1000
KALMAN_TRAIL_FRAMES = 60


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
        self.next_id = (seed["frame_id"] if seed is not None else 0) % self.stride
        self._position = int(initial_frame is not None)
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


def draw_kalman_trajectory(image, history):
    previous = None
    for box in history:
        center = None
        if box is not None:
            x, y, w, h = box
            center = (round(x+w/2), round(y+h/2))
        if previous is not None and center is not None:
            cv2.line(image, previous, center, ESTIMATE_COLOR, 1, cv2.LINE_AA)
        previous = center


def show_debug(image, snapshot, paused, processing, fps, *, trajectory=(), input_fps=None):
    display = image.copy()
    draw_kalman_trajectory(display, trajectory)
    result = snapshot["result"]
    detail = snapshot["decision"] or {}
    loss = snapshot["loss"] or {}
    engine = detail.get("engine")
    if engine == "track":
        draw_box(display, visible_fear_box(detail), FEAR_COLOR)
    if engine == "detect":
        draw_detections(display, detail)
    previewing = paused and not processing and result.status == Status.LOST
    if previewing:
        if snapshot["next_operation"] == "detect":
            for crop in snapshot["preview_crops"]:
                draw_recovery_crop(display, crop, preview=True)
        else:
            for box in snapshot["previews"]:
                dashed_box(display, box, FEAR_COLOR)
    draw_box(display, result.box, ESTIMATE_COLOR)
    status = "processing" if processing else result.status
    reason = loss.get("reason") or detail.get("reason") or detail.get("decision", "")
    score = detail.get("score") if engine == "track" else None
    label(display, status_line(result.frame_id, fps, status, reason, score, output_fps=result.output_fps,
                               kalman_fps=result.kalman_fps, input_fps=input_fps), (14, 22))
    legend = [("FEAR", FEAR_COLOR), ("Estimate", ESTIMATE_COLOR)]
    if result.status == Status.LOST or engine == "detect":
        legend.extend((("YOLO crop", YOLO_COLOR), ("Rejected", REJECTED_COLOR), ("Handoff", HANDOFF_COLOR), ("Motion lead", MOTION_COLOR)))
    for index, (name, color) in enumerate(legend):
        label(display, name, (14+94*index, 44), color)
    if previewing and snapshot["next_operation"]:
        operation = "YOLO search" if snapshot["next_operation"] == "detect" else "FEAR search center"
        label(display, f"Preview: {operation} (dashed)", (14, 66))
    cv2.imshow(WINDOW, display)


def report_debug(snapshot):
    detail = snapshot["decision"] or {}
    failure = snapshot["loss"] or {}
    outcome = detail.get("decision")
    if not failure and (not outcome or outcome in {"accepted", "seeded", "confirmation_pending", "detector_correction"}):
        return
    reason = failure.get("reason") or detail.get("reason") or outcome
    metrics = {key: value for key, value in {**detail, **failure}.items()
               if key.endswith("_threshold") or key in {"score", "prediction_iou", "motion_distance",
                                                        "appearance", "age", "rejections", "error", "jump_distance", "jump_appearance_drop"}}
    if outcome == "no_match":
        metrics["candidate_reasons"] = [item["reason"] for item in detail.get("candidates", ())]
    logger.info("Frame {} {} {}", snapshot["result"].frame_id, reason, metrics)


def replay_debug(capture, tracker, class_id, saved_seed, log, *, title=WINDOW, camera_motion=None):
    source = ReplayInput(capture, saved_seed)
    fps = source.source_fps
    paused, step, reseed, armed = True, False, saved_seed is None, True
    result = None
    processing = False
    trajectory = deque(maxlen=KALMAN_TRAIL_FRAMES)
    open_window(title)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    while True:
        if not processing and (result is None or not paused or step or reseed):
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
            previous_target = result.target_id if result is not None else None
            camera_pose = None
            if camera_motion is not None:
                box = seed.box if seed is not None else result.box if result is not None else None
                camera_pose = camera_motion.prepare(frame_id, frame_id/fps, image, box, reseed=seed is not None)
            result = tracker.submit(frame_id, frame_id/fps, image, seed=seed, debug=True, camera_pose=camera_pose)
            if result.target_id != previous_target:
                trajectory.clear()
            step = reseed = False
            processing = True
        snapshot = tracker.debug_snapshot(result, source.next_id/fps)
        if processing and tracker.wait_idle(0):
            snapshot = tracker.debug_snapshot(result, source.next_id/fps)
            processing = False
            trajectory.append(snapshot["result"].box)
            report_debug(snapshot)
            status = snapshot["result"].status
            if status == Status.TRACKING:
                armed = True
            elif status == Status.LOST and armed:
                paused, armed = True, False
                if log:
                    log.emit("debug_paused", frame_id=result.frame_id, reason="tracking_lost")
        show_debug(image, snapshot, paused, processing, fps, trajectory=trajectory, input_fps=source.input_fps)
        if tracker.worker_stalled:
            tracker.restart_worker()
            if not tracker.wait_ready():
                raise RuntimeError(tracker.last_error or "Replacement worker did not become ready")
            paused, reseed = True, True
        key = cv2.waitKey(UI_POLL_MS) & 255
        if key in (ord("q"), 27):
            return
        if key == ord(" "):
            paused = not paused
            if log:
                log.emit("debug_paused" if paused else "debug_resumed", frame_id=result.frame_id)
        if key == ord("n") and paused and not processing:
            step = True
            if log:
                log.emit("debug_step", frame_id=source.next_id)
        if key == ord("r") and paused and not processing:
            reseed = True



def choose_replay_seed(capture, directory, engine, class_id, *, title=WINDOW):
    ok, image = capture.read()
    if not ok:
        raise click.ClickException("Could not read the first video frame")
    detector = ModelFactory(directory, engine, graphs=("visdrone",))()
    try:
        candidates = [item for item in detector.detect(image) if item.class_id == class_id]
    finally:
        detector.close()
    candidate = max(candidates, key=lambda item: item.score, default=None)
    open_window(title)
    while True:
        display = image.copy()
        if candidate is not None:
            draw_box(display, candidate.box, HANDOFF_COLOR)
            label(display, f"Class {class_id}  |  Space to confirm  |  R to draw a box  |  Q to quit", (14, 24))
            if candidate in candidates:
                label(display, f"YOLO confidence {candidate.score:.3f}", (14, 46))
        else:
            label(display, f"YOLO found no class {class_id}  |  R to draw a box  |  Q to quit", (14, 24))
        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(30) & 255
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if key == ord(" ") and candidate is not None:
            return image, dict(frame_id=0, box=candidate.box, class_id=class_id)
        if key == ord("r"):
            box = cv2.selectROI(WINDOW, image, showCrosshair=True, fromCenter=False)
            if min(box[2:]) > 0:
                candidate = Detection(tuple(box), class_id)


def replay(capture, tracker, class_id, saved_seed, log, *, initial_frame=None, title=WINDOW):
    source = ReplayInput(capture, saved_seed, initial_frame)
    fps = source.source_fps
    pacer = ReplayPacer(source.input_fps)
    paused, step, reseed = initial_frame is None, False, saved_seed is None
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
            result = tracker.submit(frame_id, frame_id/fps, image, seed=seed)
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
            selection = choose_replay_seed(capture, models, engine, class_id, title=title)
            if selection is None:
                return
            initial_frame, saved_seed = selection
        with ExitStack() as stack:
            log = stack.enter_context(EdgeLog(options["log_path"])) if options["log_path"] else None
            camera_motion = None
            if options["camera_compensation"] and options["debug"]:
                camera_motion = ReplayCameraMotion(log.emit if log is not None else lambda *_args, **_fields: None)
            startup = parameters.RKNN_SIM_STARTUP_SECONDS if engine == "rknn-sim" else parameters.STALL_SECONDS
            tracker = stack.enter_context(EdgeTracker(ModelFactory(models, engine), log=log,
                                                      startup_seconds=startup,
                                                      recovery_crop_scale=parameters.REPLAY_FRAME_STRIDE,
                                                      camera_compensation=options["camera_compensation"],
                                                      prepared_camera_pose=camera_motion is not None))
            if not tracker.wait_ready():
                raise click.ClickException(tracker.last_error or "Inference worker did not become ready")
            if options["debug"]:
                replay_debug(capture, tracker, class_id, saved_seed, log, title=title, camera_motion=camera_motion)
            else:
                replay(capture, tracker, class_id, saved_seed, log, initial_frame=initial_frame, title=title)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
