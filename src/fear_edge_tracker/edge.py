"""Frame publication, selection state, and inference supervision."""
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import isfinite
import multiprocessing as mp
from threading import Condition, Thread
from time import monotonic
import numpy as np

from . import parameters as params
from .motion import Estimate, clip, iou, map_box, observation
from .types import Detection, InferenceBackend, TrackingResult
from .worker import Job, recovery_regions, run_worker

@dataclass
class Frame:
    id: int
    time: float
    image: np.ndarray
    seed: Detection | None
    target: int
    class_id: int | None
    pose: np.ndarray
    pose_frame: int | None
    pose_time: float | None


class EdgeTracker:
    def __init__(self, inference_factory: Callable[[], InferenceBackend], *, freshness_seconds=params.FRESHNESS_SECONDS,
                 history_seconds=params.HISTORY_SECONDS, tracker_score=params.TRACKER_SCORE,
                 appearance=params.APPEARANCE_THRESHOLD,
                 appearance_gap=params.APPEARANCE_GAP, camera_compensation=params.CAMERA_COMPENSATION, log=None, clock=monotonic):
        if not isfinite(history_seconds) or not 0 < freshness_seconds <= history_seconds:
            raise ValueError("Require 0 < freshness_seconds <= history_seconds < infinity")
        if not all(isfinite(value) for value in (tracker_score, appearance, appearance_gap)) or not (
            0 <= tracker_score <= 1 and -1 <= appearance <= 1 and 0 <= appearance_gap <= 2
        ):
            raise ValueError("Invalid confidence or appearance thresholds")
        self._factory = inference_factory
        self._freshness, self._history = freshness_seconds, history_seconds
        self._score, self._appearance, self._gap = tracker_score, appearance, appearance_gap
        self._clock, self._log = clock, log
        self._condition = Condition()
        self._closed = self._replace = self._stalled = self._ready = False
        self._last_error = None
        self._latest_id, self._latest_time = None, None
        self._target = self._serial = 0
        self._active = self._started = None
        self._camera = None
        if camera_compensation:
            from .camera import CameraMotion
            self._camera = CameraMotion(self._emit)
        self._reset()
        self._emit("pipeline_started", freshness_seconds=self._freshness, history_seconds=self._history,
                   tracker_score=self._score, appearance=self._appearance, appearance_gap=self._gap,
                   stall_seconds=params.STALL_SECONDS, inference_factory=repr(inference_factory),
                   camera_compensation=camera_compensation)
        self._supervisor = Thread(target=self._supervise, daemon=True)
        self._supervisor.start()

    def _emit(self, event, **fields):
        if self._log is not None:
            self._log.emit(event, **fields)

    def _set_status(self, status):
        if self._status != status:
            self._emit("tracking_transition", target_id=self._target, old_status=self._status, status=status)
            self._status = status

    def _reset(self):
        self._target += 1
        self._seed = self._pending = self._estimate = self._measurement = None
        self._reference = self._template = self._trusted = self._hint = self._class_id = None
        self._weak_observation = self._weak_hint = None
        self._last_fear_box = self._fear_search_anchor = None
        self._rejections = self._confirmations = 0
        self._detector_turn = True
        self._last_decision = None
        self._debug_frame = self._debug_loss = None
        self._status = "acquiring"
        if self._camera is not None:
            self._camera.reset()

    @property
    def last_error(self) -> str | None:
        with self._condition:
            return self._last_error

    @property
    def worker_stalled(self):
        with self._condition:
            self._watchdog()
            return self._stalled

    @property
    def last_decision(self):
        with self._condition:
            return None if self._last_decision is None else self._last_decision.copy()

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Tracker is closed")

    def reset_selection(self) -> None:
        with self._condition:
            self._require_open()
            self._reset()
            self._condition.notify_all()

    def restart_worker(self) -> None:
        with self._condition:
            self._require_open()
            if not self._replace:
                self._replace = self._stalled = True
                self._condition.notify_all()

    @staticmethod
    def _validate_seed(seed, image):
        if not isinstance(seed, Detection) or type(seed.class_id) is not int or not 0 <= seed.class_id < params.DETECTOR_CLASS_COUNT:
            raise ValueError(f"Seed requires a VisDrone class ID from 0 to {params.DETECTOR_CLASS_COUNT-1}")
        if len(seed.box) != 4 or not all(isfinite(value) for value in seed.box):
            raise ValueError("Seed box must contain four finite values")
        box = clip(seed.box, image.shape[1], image.shape[0])
        if box is None:
            raise ValueError("Seed box must overlap the frame")
        return Detection(tuple(map(float, box)), seed.class_id, seed.score)

    def submit(self, frame_id: int, capture_time: float, frame: np.ndarray, *,
               seed: Detection | None = None, debug: bool = False) -> TrackingResult:
        """Publish one immutable estimate and offer the copied frame for inference."""
        if type(frame_id) is not int or not isfinite(capture_time):
            raise ValueError("Expected integer frame ID and finite capture time")
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or (
            frame.shape[2] != 3 or min(frame.shape[:2]) == 0
        ):
            raise ValueError("Expected a nonempty uint8 BGR image")
        if seed is not None:
            seed = self._validate_seed(seed, frame)
        image = frame.copy(order="C")
        with self._condition:
            self._require_open()
            if self._latest_id is not None and (frame_id <= self._latest_id or capture_time <= self._latest_time):
                raise ValueError("Frame IDs and capture times must increase")
            self._watchdog()
            if seed is not None:
                if self._stalled:
                    raise RuntimeError("Wait for the replacement worker before reseeding")
                self._reset()
                self._class_id = seed.class_id
            self._latest_id, self._latest_time = frame_id, float(capture_time)
            pose, pose_frame, pose_time = self._camera.pose() if self._camera else (np.eye(3), None, None)
            packet = Frame(frame_id, float(capture_time), image, seed, self._target,
                           self._class_id, pose, pose_frame, pose_time)
            was_lost = self._status == "lost"
            result = self._publish(packet)
            if debug:
                self._debug_frame = packet
                self._debug_loss = None
                if not was_lost and self._status == "lost":
                    self._debug_loss = dict(reason="measurement_timeout", age=result.measurement_age,
                                            freshness_threshold=self._freshness)
                    self._emit("debug_loss", frame_id=frame_id, target_id=packet.target, **self._debug_loss)
            if seed is not None:
                self._seed = packet
            elif self._class_id is not None and not self._stalled and not (debug and self._debug_loss):
                if self._pending is not None:
                    self._emit("pending_frame_replaced", frame_id=self._pending.id, replacement=frame_id)
                self._pending = packet
            if self._camera is not None and not self._stalled:
                self._camera.offer(packet, seed.box if seed is not None else result.box)
            self._emit("result_published", pose_frame=pose_frame,
                       pose_age=None if pose_time is None else packet.time-pose_time, **asdict(result))
            self._condition.notify_all()
            return result

    def _publish(self, frame):
        box = sigma = age = None
        if self._estimate is not None:
            age = frame.time-self._estimate.time
            box, sigma, _ = self._estimate.predict(frame.time).geometry(frame.pose)
            if age > self._freshness and self._status in ("tracking", "coasting"):
                self._lost()
        status = "stalled" if self._stalled else self._status
        return TrackingResult(frame.id, frame.time, frame.target, box, status, self._measurement, age, sigma)

    def _lost(self):
        self._confirmations = 0
        self._detector_turn = True
        self._template = self._trusted
        self._set_status("lost")

    def _watchdog(self):
        if self._started is not None and not self._stalled and self._clock()-self._started >= params.STALL_SECONDS:
            self._stalled = True
            self._last_error = "Inference worker stalled"
            self._emit("worker_stalled", job_id=self._active.id if self._active else None)

    def debug_snapshot(self, result, next_capture_time):
        """Inspect the last debug submission without scheduling additional inference."""
        with self._condition:
            frame = self._debug_frame
            key = (result.target_id, result.frame_id)
            if frame is None or (frame.target, frame.id) != key or (self._target, self._latest_id) != key:
                return None
            estimate = self._estimate
            status = "stalled" if self._stalled else self._status
            view = replace(result, status=status)
            next_operation, previews, preview_crops = None, [], []
            if estimate is not None:
                box, sigma, _ = estimate.predict(frame.time).geometry(frame.pose)
                view = replace(view, box=box, position_std=sigma, measurement_frame=self._measurement,
                               measurement_age=frame.time-estimate.time)
                if status != "stalled":
                    next_operation = self._next_mode()
                    planned = estimate.predict(next_capture_time)
                    if next_operation == "detect":
                        hint, weak_hint = self._fresh_hint(next_capture_time, frame.pose)
                        job = Job(0, frame, next_operation, planned, self._reference, self._template,
                                  self._trusted, hint, weak_hint,
                                  self._fear_search_region(next_capture_time, frame.pose))
                        preview_crops = recovery_regions(job)
                        previews = [crop["box"] for crop in preview_crops]
                    else:
                        previews = [planned.geometry(frame.pose)[0]]
            detail = self._last_decision
            if detail is not None and (detail["target_id"], detail["frame_id"]) != (frame.target, frame.id):
                detail = None
            return dict(result=view, decision=detail, loss=self._debug_loss,
                        next_operation=next_operation, previews=previews, preview_crops=preview_crops,
                        class_id=frame.class_id)

    def _next_mode(self):
        return "detect" if self._status == "lost" and self._detector_turn else "track"

    def _fresh_hint(self, capture_time, pose):
        if self._weak_hint is not None and capture_time-self._weak_hint[0] <= params.RECOVERY_WEAK_HINT_SECONDS:
            return map_box(self._weak_hint[1], pose), True
        if self._hint is not None and capture_time-self._hint[0] <= self._history:
            return self._hint[1], False
        return None, False

    def _fear_search_region(self, capture_time, pose):
        if self._fear_search_anchor is None:
            return None
        time, box, velocity = self._fear_search_anchor
        if capture_time-time > params.FEAR_SEARCH_MOTION_MAX_GAP_SECONDS:
            return None
        projected_velocity = pose[:2, :2] @ velocity if velocity is not None else None
        return map_box(box, pose), projected_velocity

    def _remember_fear_box(self, capture_time, box):
        previous, self._last_fear_box = self._last_fear_box, None
        if box is None:
            return None
        self._last_fear_box = (capture_time, box)
        if previous is None:
            return None
        elapsed = capture_time-previous[0]
        if (0 < elapsed <= params.FEAR_SEARCH_MOTION_MAX_GAP_SECONDS
                and iou(previous[1], box) >= params.FEAR_SEARCH_MOTION_MIN_IOU):
            return (observation(box)[:2]-observation(previous[1])[:2])/elapsed
        return None

    def _remember_weak_hint(self, job, response, box):
        previous, self._weak_observation = self._weak_observation, None
        if (box is None or not params.RECOVERY_WEAK_HINT_SCORE <= response.get("score", 0.) < self._score
                or response.get("appearance", -1.) < params.RECOVERY_WEAK_HINT_APPEARANCE):
            return
        capture_time = job.frame.time
        self._weak_observation = (capture_time, box)
        if previous is None or capture_time-previous[0] > params.RECOVERY_WEAK_HINT_SECONDS:
            return
        prior_box = previous[1]
        center = observation(box)[:2]
        travel = center-observation(prior_box)[:2]
        offset = center-job.estimate.state[:2]
        if iou(box, prior_box) >= params.RECOVERY_WEAK_HINT_IOU and travel @ offset > 0:
            self._weak_hint = (capture_time, box)
            response["recovery_hint_qualified"] = True

    def _take(self):
        if self._stalled or not self._ready or self._active is not None:
            return None
        if self._seed is not None:
            frame, self._seed = self._seed, None
            mode, prediction = "seed", None
        elif self._pending is not None and self._estimate is not None:
            frame, self._pending = self._pending, None
            prediction = self._estimate.predict(frame.time)
            mode = self._next_mode()
        else:
            return None
        self._serial += 1
        hint, weak_hint = self._fresh_hint(frame.time, frame.pose)
        fear_search = self._fear_search_region(frame.time, frame.pose) if mode == "detect" else None
        if mode == "detect":
            self._fear_search_anchor = None
        self._active = Job(self._serial, frame, mode, prediction, self._reference,
                           self._template, self._trusted, hint, weak_hint, fear_search)
        return self._active

    def _commit(self, job, response):
        frame = job.frame
        age = self._latest_time-frame.time
        if self._stalled or frame.target != self._target:
            return "discarded"
        if job.mode != "seed" and age > self._history:
            if self._status == "lost" and job.mode == "track":
                self._lost()
            return "expired"
        if "error" in response:
            self._last_error = response["error"]
        raw = response["box"]
        box = None
        if raw is not None and len(raw) == 4 and all(isfinite(value) for value in raw):
            box = clip(raw, frame.image.shape[1], frame.image.shape[0])
        stabilized = map_box(box, np.linalg.inv(frame.pose)) if box is not None else None
        if job.mode == "seed":
            if box is None:
                return "seed_failed"
            self._commit_seed(job, box, stabilized, age)
            return "seeded"
        if job.mode == "detect":
            self._detector_turn = False
            self._confirmations = 0
            self._hint = None
            if box is None:
                return "no_match"
            self._weak_observation = self._weak_hint = None
            self._last_fear_box = None
            self._estimate = (Estimate.seed(frame.time, stabilized) if response["reset"]
                              else job.estimate.correct(stabilized))
            self._measurement = frame.id
            if response["template"]:
                self._template = job.id
            return "detector_correction"
        return self._commit_track(job, response, box, stabilized, age)

    def _commit_seed(self, job, box, stabilized, age):
        self._estimate = Estimate.seed(job.frame.time, stabilized)
        self._measurement = job.frame.id
        self._reference = box
        self._template = self._trusted = job.id
        self._set_status("tracking")
        if age > self._freshness:
            self._lost()

    def _commit_track(self, job, response, box, stabilized, age):
        lost = self._status == "lost"
        response.update(score_threshold=self._score, iou_threshold=params.MIN_PREDICTION_IOU,
                        motion_threshold=params.MOTION_GATE, appearance_threshold=self._appearance,
                        tracker_iou_loss_enabled=params.ENABLE_TRACKER_IOU_LOSS,
                        fear_motion_gate_enabled=params.ENABLE_FEAR_MOTION_GATE,
                        freshness_threshold=self._freshness, age=age)
        self._remember_weak_hint(job, response, stabilized)
        fear_velocity = self._remember_fear_box(job.frame.time, stabilized)
        score_ok = box is not None and response.get("score", 0.) >= self._score
        if box is not None:
            response["prediction_iou"] = float(iou(box, job.estimate.geometry(job.frame.pose)[0]))
            response["motion_distance"] = job.estimate.distance_squared(stabilized)
        motion_ok = score_ok and (not params.ENABLE_FEAR_MOTION_GATE
                                  or response["motion_distance"] <= params.MOTION_GATE)
        overlap = response.get("prediction_iou", 0.)
        low_tracking_iou = (params.ENABLE_TRACKER_IOU_LOSS and score_ok and not lost
                            and overlap < params.MIN_PREDICTION_IOU)
        borderline = low_tracking_iou and motion_ok and overlap >= params.COAST_MIN_PREDICTION_IOU
        if low_tracking_iou and not borderline:
            self._hint = None
            self._lost()
            return "tracker_prediction_iou_low"
        recovery_ok = (age <= self._freshness and response.get("appearance", -1.) >= self._appearance
                       and overlap >= params.RECOVERY_CONFIRMATION_IOU)
        if not motion_ok or borderline or (lost and not recovery_ok):
            if not lost and score_ok and not motion_ok:
                self._hint = (job.frame.time, box)
            self._rejections += 1
            response["rejections"] = self._rejections
            response["reason"] = (
                "inference_error" if "error" in response else
                "invalid_box" if box is None else "low_confidence" if not score_ok else
                "motion_gate_failed" if not motion_ok else "borderline_prediction_iou" if borderline else
                "stale_confirmation" if age > self._freshness else
                "recovery_iou_low" if overlap < params.RECOVERY_CONFIRMATION_IOU else "appearance_below_threshold"
            )
            if borderline:
                response["coast_iou_threshold"] = params.COAST_MIN_PREDICTION_IOU
            if lost:
                response["recovery_iou_threshold"] = params.RECOVERY_CONFIRMATION_IOU
            early_yolo = (params.LOW_FEAR_SCORE_TRIGGERS_YOLO and response["reason"] == "low_confidence"
                          and isfinite(response.get("score", float("nan"))))
            if early_yolo:
                self._fear_search_anchor = (job.frame.time, stabilized, fear_velocity)
            if lost or early_yolo or self._rejections >= params.MAX_REJECTIONS:
                self._lost()
            else:
                self._set_status("coasting")
            if borderline:
                return "tracker_prediction_iou_low"
            return "low_score_or_invalid" if not score_ok else "motion_gate_failed" if not motion_ok else "confirmation_rejected"
        self._estimate = job.estimate.correct(stabilized)
        self._measurement = job.frame.id
        self._rejections = 0
        self._hint = self._weak_observation = self._weak_hint = None
        if lost:
            self._confirmations += 1
            if self._confirmations < params.CONFIRMATIONS:
                self._detector_turn = False
                return "confirmation_pending"
            self._template = job.id
        self._trusted, self._reference = job.id, box
        self._set_status("tracking")
        return "accepted"

    def drop_pending(self):
        with self._condition:
            if self._pending is not None:
                self._emit("pending_frame_dropped", frame_id=self._pending.id)
                self._pending = None
            self._condition.notify_all()

    def wait_ready(self, timeout: float | None = None) -> bool:
        with self._condition:
            self._condition.wait_for(lambda: self._closed or (self._ready and not self._stalled)
                                     or (self._stalled and not self._replace), timeout=timeout)
            return self._ready and not self._stalled and not self._closed

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: self._closed or self._stalled or (self._ready and
                    self._active is None and self._seed is None and
                    (self._pending is None or self._estimate is None)),
                timeout=timeout,
            )

    def _read(self, connection, replacing):
        event, value = connection.recv()
        with self._condition:
            if event == "ready":
                self._ready = True
                self._started = None
                if replacing:
                    self._reset()
                    self._replace = self._stalled = False
                    self._emit("worker_restarted", target_id=self._target)
            elif event == "fatal":
                raise RuntimeError(value)
            elif event == "started":
                self._started = value if self._clock is monotonic else self._clock()
                self._emit("inference_started", job_id=self._active.id, frame_id=self._active.frame.id,
                           engine=self._active.mode)
            elif event == "result":
                self._watchdog()
                job = self._active
                elapsed_ms = None if self._started is None else (self._clock()-self._started)*1000
                status_before = self._status
                decision = self._commit(job, value)
                if (status_before != "lost" and self._status == "lost"
                        and self._debug_frame is job.frame):
                    self._debug_loss = dict(reason=value.get("reason", decision))
                self._emit("inference_finished", job_id=job.id, frame_id=job.frame.id, duration_ms=elapsed_ms)
                frame = job.frame
                detail = dict(job_id=job.id, frame_id=frame.id, target_id=frame.target,
                              engine=job.mode, decision=decision, pose_frame=frame.pose_frame,
                              pose_age=None if frame.pose_time is None else frame.time-frame.pose_time, **value)
                if job.frame.target == self._target:
                    self._last_decision = detail
                self._emit("measurement_decision", **detail)
                self._active = self._started = None
            self._condition.notify_all()

    def _supervise(self):
        context = mp.get_context("spawn")
        while True:
            with self._condition:
                if self._closed:
                    return
                replacing = self._replace
            parent, child = context.Pipe()
            process = context.Process(target=run_worker, args=(child, self._factory, self._appearance, self._gap),
                                      daemon=True)
            try:
                process.start()
                child.close()
                with self._condition:
                    self._started = self._clock()
                self._drive(parent, replacing)
            except (OSError, EOFError, RuntimeError, TypeError, AttributeError, ValueError) as error:
                with self._condition:
                    self._last_error = str(error) or "Inference process exited"
                    self._stalled = True
                    self._replace = False
                    self._condition.notify_all()
            finally:
                child.close()
                parent.close()
                if process.pid is not None:
                    process.join(params.WORKER_EXIT_GRACE_SECONDS)
                    if process.is_alive():
                        process.terminate()
                        process.join(params.WORKER_TERMINATE_GRACE_SECONDS)
                    if process.is_alive():
                        process.kill()
                        process.join()
                    process.close()
                with self._condition:
                    self._ready = False
                    self._active = self._started = None
                    self._condition.notify_all()
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._replace)
                if self._closed:
                    return

    def _drive(self, connection, replacing):
        while True:
            with self._condition:
                self._watchdog()
                if self._closed or (self._replace and not replacing) or (replacing and self._stalled and
                    self._started is not None and self._clock()-self._started >= params.STALL_SECONDS):
                    if replacing and not self._closed and not self._ready:
                        raise RuntimeError("Replacement inference process failed to start")
                    return
                job = self._take()
            if job is not None:
                connection.send(job)
            if connection.poll(params.WORKER_POLL_SECONDS):
                self._read(connection, replacing)
                replacing = replacing and not self._ready

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._supervisor.join()
        if self._camera is not None:
            self._camera.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
