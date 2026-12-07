"""Frame-exact replay and its diagnostic overlay."""
from collections import deque

import cv2
from loguru import logger

from fear_edge_tracker import Detection, Status
from fear_edge_tracker.debug.camera import ReplayCameraMotion
from fear_edge_tracker.debug.session import DebugTracker

if __package__:
    from .video_demo import (
        ESTIMATE_COLOR, FEAR_COLOR, HANDOFF_COLOR, MOTION_COLOR, REJECTED_COLOR,
        WINDOW, YOLO_COLOR, ReplayInput, dashed_box, draw_box, draw_detections,
        draw_recovery_crop, label, open_window, status_line, visible_fear_box,
    )
else:
    from video_demo import (
        ESTIMATE_COLOR, FEAR_COLOR, HANDOFF_COLOR, MOTION_COLOR, REJECTED_COLOR,
        WINDOW, YOLO_COLOR, ReplayInput, dashed_box, draw_box, draw_detections,
        draw_recovery_crop, label, open_window, status_line, visible_fear_box,
    )

UI_POLL_MS = 10
KALMAN_TRAIL_FRAMES = 60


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
            result = tracker.submit(frame_id, frame_id/fps, image, seed=seed, camera_pose=camera_pose)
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
