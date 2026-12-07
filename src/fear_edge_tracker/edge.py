"""Frame publication, selection state, and inference supervision."""
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from math import hypot, isfinite
import multiprocessing as mp
from threading import Condition, Thread
from time import monotonic
from typing import Any
import numpy as np
from loguru import logger

from . import parameters as params
from .motion import Box, Estimate, clip, iou, map_box, observation
from .pipeline import PRODUCTION_SUBMISSION, Frame, InferenceInbox
from .telemetry.records import publication_record
from .types import Detection, InferenceBackend, Status, TrackingResult
from .worker import Job, JobMode, run_worker

try:
    PACKAGE_VERSION = version("fear-edge-tracker")
except PackageNotFoundError:
    PACKAGE_VERSION = "unknown"

def _sample_fps(samples, now):
    samples.append(now)
    elapsed = samples[-1]-samples[0]
    return (len(samples)-1)/elapsed if elapsed > 0 else None


class _Decision(StrEnum):
    DISCARDED = "discarded"
    EXPIRED = "expired"
    SEED_FAILED = "seed_failed"
    SEEDED = "seeded"
    NO_MATCH = "no_match"
    DETECTOR_CORRECTION = "detector_correction"
    TRACKER_JUMP = "tracker_jump"
    CONFIRMATION_PENDING = "confirmation_pending"
    ACCEPTED = "accepted"
    CONFIRMATION_REJECTED = "confirmation_rejected"
    LOW_SCORE_OR_INVALID = "low_score_or_invalid"


@dataclass(frozen=True, slots=True)
class _InferenceResponse:
    box: Box | None
    score: float | None
    appearance: float | None
    error: str | None
    reset: bool | None
    template: bool | None
    record: dict[str, Any]

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "_InferenceResponse":
        return cls(
            box=record["box"],
            score=record.get("score"),
            appearance=record.get("appearance"),
            error=record.get("error"),
            reset=record.get("reset"),
            template=record.get("template"),
            record=record,
        )


class TrackerCore:
    def __init__(self, inference_factory: Callable[[], InferenceBackend], *, freshness_seconds=params.FRESHNESS_SECONDS,
                 history_seconds=params.HISTORY_SECONDS, tracker_score=params.TRACKER_SCORE,
                 appearance=params.APPEARANCE_THRESHOLD,
                 appearance_gap=params.APPEARANCE_GAP, camera_compensation=params.CAMERA_COMPENSATION,
                 startup_seconds=params.STALL_SECONDS, recovery_crop_scale=1, prepared_camera_pose=False,
                 log=None, clock=monotonic, diagnostics=False):
        if not isfinite(history_seconds) or not 0 < freshness_seconds <= history_seconds:
            raise ValueError("Require 0 < freshness_seconds <= history_seconds < infinity")
        if not all(isfinite(value) for value in (tracker_score, appearance, appearance_gap)) or not (
            0 <= tracker_score <= 1 and -1 <= appearance <= 1 and 0 <= appearance_gap <= 2
        ):
            raise ValueError("Invalid confidence or appearance thresholds")
        if not isfinite(startup_seconds) or startup_seconds <= 0:
            raise ValueError("startup_seconds must be finite and positive")
        if type(recovery_crop_scale) is not int or recovery_crop_scale < 1:
            raise ValueError("recovery_crop_scale must be a positive integer")
        self._recovery_crop_scale = recovery_crop_scale
        self._startup_seconds = startup_seconds
        self._factory = inference_factory
        self._freshness, self._history = freshness_seconds, history_seconds
        self._score, self._appearance, self._gap = tracker_score, appearance, appearance_gap
        self._clock, self._log = clock, log
        self._detailed = diagnostics or log is not None
        if params.OUTPUT_FPS_SAMPLE_COUNT < 2:
            raise ValueError("OUTPUT_FPS_SAMPLE_COUNT must be at least two")
        self._publication_times = deque(maxlen=params.OUTPUT_FPS_SAMPLE_COUNT)
        self._kalman_publication_times = deque(maxlen=params.OUTPUT_FPS_SAMPLE_COUNT)
        self._condition = Condition()
        self._closed = self._replace = self._stalled = self._ready = False
        self._last_error = None
        self._latest_id, self._latest_time = None, None
        self._target = self._serial = 0
        self._active = self._started = None
        self._camera = None
        self._prepared_camera_pose = prepared_camera_pose
        if camera_compensation and not prepared_camera_pose:
            from .camera import CameraMotion
            self._camera = CameraMotion(self._emit if log is not None else None)
        self._submission_policy = PRODUCTION_SUBMISSION
        self._reset()
        self._emit("pipeline_started", freshness_seconds=self._freshness, history_seconds=self._history,
                   tracker_score=self._score, appearance=self._appearance, appearance_gap=self._gap,
                   stall_seconds=params.STALL_SECONDS, startup_seconds=self._startup_seconds, inference_factory=repr(inference_factory),
                   camera_compensation=camera_compensation or prepared_camera_pose,
                   camera_pose_mode="prepared" if prepared_camera_pose else "background" if self._camera else "off")
        self._supervisor = Thread(target=self._supervise, daemon=True)
        self._supervisor.start()
        logger.info("FEAR Edge Tracker {} initialized, camera pose mode={}", PACKAGE_VERSION,
                    "prepared" if prepared_camera_pose else "background" if self._camera else "off")

    def _emit(self, event, **fields):
        if self._log is not None:
            self._log.emit(event, **fields)

    def _set_status(self, status: Status):
        if self._status != status:
            self._emit("tracking_transition", target_id=self._target, old_status=self._status, status=status)
            self._status = status

    def _reset(self):
        self._kalman_publication_times.clear()
        self._target += 1
        self._inbox = InferenceInbox()
        self._estimate = self._measurement = None
        self._reference = self._template = self._trusted = self._class_id = None
        self._weak_observation = self._weak_hint = None
        self._last_fear_box = self._fear_search_anchor = self._jump_anchor = None
        self._accepted_fear = []
        self._rejections = self._confirmations = 0
        self._detector_turn = True
        self._last_decision = self._last_tracker_decision = None
        self._submission_policy.reset()
        self._submission_policy = PRODUCTION_SUBMISSION
        self._status = Status.ACQUIRING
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

    @property
    def last_tracker_decision(self):
        """Latest completed FEAR result for the active selection."""
        with self._condition:
            return None if self._last_tracker_decision is None else self._last_tracker_decision.copy()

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
                logger.info("Inference worker restart requested")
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

    """
    Library loop entry point for publishing frames and receiving tracking results. The tracker maintains a single selection at a time, which is reset when the selection is lost or when a new seed is submitted. The tracker can be configured to use a background camera motion compensation thread or to accept prepared camera poses with each frame submission.
    """
    def submit(self, frame_id: int, capture_time: float, frame: np.ndarray, *,
               seed: Detection | None = None, camera_pose=None,
               policy=PRODUCTION_SUBMISSION) -> TrackingResult:
        """Publish one estimate. Prepared poses are (matrix, source frame ID, capture time).

        library’s per-frame entry point. Its job is to accept a frame,
        return a TrackingResult from the latest committed estimate,
        and offer the frame for background inference. It returns without waiting for FEAR or YOLO.
        """
        if type(frame_id) is not int or not isfinite(capture_time):
            raise ValueError("Expected integer frame ID and finite capture time")
        if self._prepared_camera_pose != (camera_pose is not None):
            raise ValueError("Supply camera_pose only in prepared camera pose mode")
        if camera_pose is not None:
            matrix, pose_id, pose_time = camera_pose
            matrix = np.array(matrix, dtype=float, copy=True)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[2], (0., 0., 1.))
                    or not np.allclose(matrix[:2, :2].T @ matrix[:2, :2], np.eye(2))
                    or np.linalg.det(matrix[:2, :2]) <= 0
                    or type(pose_id) is not int or pose_id > frame_id
                    or not isfinite(pose_time) or pose_time > capture_time):
                raise ValueError("Expected a rigid camera pose from this frame or an earlier frame")
            camera_pose = (matrix, pose_id, pose_time)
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
            if camera_pose is not None:
                pose, pose_frame, pose_time = camera_pose
            elif self._camera is not None:
                pose, pose_frame, pose_time = self._camera.pose()
            else:
                pose, pose_frame, pose_time = np.eye(3), None, None
            packet = Frame(frame_id, float(capture_time), image, seed, self._target,
                           self._class_id, pose, pose_frame, pose_time, self._detailed or policy.detailed)
            status_before = self._status
            self._submission_policy = policy
            result = self._publish(packet)
            allowed = policy.published(self, packet, result, status_before)
            if seed is not None or (self._class_id is not None and not self._stalled and allowed):
                replaced = self._inbox.offer(packet)
                if replaced is not None:
                    self._emit("pending_frame_replaced", frame_id=replaced.id, replacement=frame_id)
            if self._camera is not None and not self._stalled:
                self._camera.offer(packet, seed.box if seed is not None else result.box)
            if self._log is not None:
                self._emit("result_published", **publication_record(packet, result))
            self._condition.notify_all()
            return result

    def _publish(self, frame):
        """Build the result for a submitted frame from the latest estimate.

        Predict at the frame's capture time and project the box into image
        coordinates using its camera pose. Return no box until an estimate
        exists. Mark tracking or coasting as lost if the measurement has
        expired, and update the publication rate counters.
        """
        box = sigma = age = None
        if self._estimate is not None:
            age = frame.time-self._estimate.time
            box, sigma, _ = self._estimate.predict(frame.time).geometry(frame.pose)
            if age > self._freshness and self._status in (Status.TRACKING, Status.COASTING):
                self._lost("measurement expired")
        status = Status.STALLED if self._stalled else self._status
        now = self._clock()
        output_fps = _sample_fps(self._publication_times, now)
        kalman_fps = _sample_fps(self._kalman_publication_times, now) if box is not None else None
        return TrackingResult(frame.id, frame.time, frame.target, box, status, self._measurement, age, sigma,
                              output_fps=output_fps, kalman_fps=kalman_fps)

    def _lost(self, reason):
        if self._status != Status.LOST:
            logger.warning("Tracking lost for target {} at frame {}: {}", self._target, self._latest_id, reason)
        self._accepted_fear.clear()
        self._confirmations = 0
        self._detector_turn = True
        self._template = self._trusted
        self._set_status(Status.LOST)

    def _watchdog(self):
        deadline = params.STALL_SECONDS if self._ready else self._startup_seconds
        if self._started is None or self._stalled:
            return
        elapsed = self._clock()-self._started
        if elapsed >= deadline:
            self._stalled = True
            self._last_error = "Inference worker stalled"
            if self._active is not None:
                logger.error("Inference watchdog stalled job {} at frame {} ({}) after {:.3f}s, limit {:.3f}s",
                             self._active.id, self._active.frame.id, self._active.mode, elapsed, deadline)
            self._emit("worker_stalled", job_id=self._active.id if self._active else None)

    def _next_mode(self) -> JobMode:
        return JobMode.DETECT if self._status == Status.LOST and self._detector_turn else JobMode.TRACK

    def _fresh_hint(self, capture_time, pose):
        if self._weak_hint is not None and capture_time-self._weak_hint[0] <= params.RECOVERY_WEAK_HINT_SECONDS:
            return map_box(self._weak_hint[1], pose)
        return None

    def _fear_search_region(self, capture_time, pose):
        if self._jump_anchor is not None:
            box, velocity = self._jump_anchor
            return map_box(box, pose), pose[:2, :2] @ velocity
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

    def _remember_weak_hint(self, job, response: _InferenceResponse, box):
        previous, self._weak_observation = self._weak_observation, None
        score = response.score if response.score is not None else 0.
        appearance = response.appearance if response.appearance is not None else -1.
        if (box is None or not params.RECOVERY_WEAK_HINT_SCORE <= score < self._score
                or appearance < params.RECOVERY_WEAK_HINT_APPEARANCE):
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
            response.record["recovery_hint_qualified"] = True

    def _plan_job(self, frame, job_id):
        """Build a job from committed state without consuming any recovery inputs."""
        mode = JobMode.SEED if frame.seed is not None else self._next_mode()
        prediction = None if mode is JobMode.SEED else self._estimate.predict(frame.time)
        hint = self._fresh_hint(frame.time, frame.pose)
        fear_search = self._fear_search_region(frame.time, frame.pose) if mode is JobMode.DETECT else None
        return Job(job_id, frame, mode, prediction, self._reference, self._template,
                   self._trusted, hint, fear_search, self._jump_anchor is not None,
                   recovery_crop_scale=self._recovery_crop_scale, detailed=frame.detailed)

    def _take(self):
        if self._stalled or not self._ready or self._active is not None:
            return None
        frame = self._inbox.take(initialized=self._estimate is not None)
        if frame is None:
            return None
        self._serial += 1
        self._active = self._plan_job(frame, self._serial)
        if self._active.mode is JobMode.DETECT:
            self._fear_search_anchor = None
        return self._active

    def _commit(self, job: Job, response: _InferenceResponse) -> _Decision:
        frame = job.frame
        age = self._latest_time-frame.time
        if self._stalled or frame.target != self._target:
            return _Decision.DISCARDED
        if job.mode is not JobMode.SEED and age > self._history:
            if self._status == Status.LOST and job.mode is JobMode.TRACK:
                self._lost("expired recovery result")
            return _Decision.EXPIRED
        if response.error is not None:
            self._last_error = response.error
        raw = response.box
        box = None
        if raw is not None and len(raw) == 4 and all(isfinite(value) for value in raw):
            box = clip(raw, frame.image.shape[1], frame.image.shape[0])
        stabilized = map_box(box, np.linalg.inv(frame.pose)) if box is not None else None
        if job.mode is JobMode.SEED:
            if box is None:
                return _Decision.SEED_FAILED
            self._commit_seed(job, box, stabilized, age)
            return _Decision.SEEDED
        if job.mode is JobMode.DETECT:
            self._confirmations = 0
            if box is None:
                return _Decision.NO_MATCH
            self._detector_turn = False
            self._weak_observation = self._weak_hint = None
            self._last_fear_box = None
            self._estimate = (Estimate.seed(frame.time, stabilized) if response.reset
                              else job.estimate.correct(stabilized))
            self._measurement = frame.id
            if response.template:
                self._template = job.id
            return _Decision.DETECTOR_CORRECTION
        return self._commit_track(job, response, box, stabilized, age)

    def _commit_seed(self, job, box, stabilized, age):
        self._estimate = Estimate.seed(job.frame.time, stabilized)
        self._measurement = job.frame.id
        self._reference = box
        self._template = self._trusted = job.id
        self._set_status(Status.TRACKING)
        if age > self._freshness:
            self._lost("seed measurement expired")
        else:
            logger.info("Started FEAR tracking for target {} at frame {}", self._target, job.frame.id)

    def _detect_fear_jump(self, capture_time, box, response: _InferenceResponse, *, detailed):
        appearance = response.appearance
        if len(self._accepted_fear) < 2 or appearance is None or not isfinite(appearance):
            return False
        (older_time, older, _), (previous_time, previous, previous_appearance) = self._accepted_fear
        window = params.FEAR_SEARCH_MOTION_MAX_GAP_SECONDS
        if not (0 < previous_time-older_time <= window and 0 < capture_time-previous_time <= window):
            return False
        center = observation(previous)[:2]
        velocity = (center-observation(older)[:2])/(previous_time-older_time)
        expected = center+velocity*(capture_time-previous_time)
        distance = float(np.linalg.norm(observation(box)[:2]-expected)/hypot(*previous[2:]))
        drop = float(previous_appearance-appearance)
        if detailed:
            response.record.update(
                jump_distance=distance, jump_distance_threshold=params.FEAR_JUMP_MIN_DISTANCE,
                jump_appearance_drop=drop, jump_appearance_drop_threshold=params.FEAR_JUMP_MIN_APPEARANCE_DROP,
            )
        if distance < params.FEAR_JUMP_MIN_DISTANCE or drop < params.FEAR_JUMP_MIN_APPEARANCE_DROP:
            return False
        self._jump_anchor = (previous, velocity)
        self._last_fear_box = self._weak_observation = self._weak_hint = self._fear_search_anchor = None
        self._lost("FEAR jump with appearance drop")
        return True

    def _commit_track(
        self,
        job: Job,
        response: _InferenceResponse,
        box: Box | None,
        stabilized: Box | None,
        age: float,
    ) -> _Decision:
        """Decide whether a FEAR search result should correct the Kalman estimate.

        Accepted boxes correct the prediction for the searched frame. Rejected
        boxes leave the estimate in place and can trigger coasting or YOLO
        recovery. During recovery, accepted results must also be fresh and
        pass the appearance and prediction-overlap checks. Tracking resumes
        after the required confirmations.

        Parameters
        ----------
        job
            The track job, which holds the searched frame, its camera pose,
            and the Kalman estimate predicted to that frame's capture time.
        response
            The typed FEAR score, appearance similarity, and inference error.
            Diagnostics and rejection reasons are added to its backing worker
            record for replay and telemetry.
        box
            The FEAR box clipped to the searched image, as
            (x, y, width, height) in pixels, or None if invalid.
        stabilized
            The same box mapped into stabilized coordinates using the inverse
            of the searched frame's camera pose, or None if the box is invalid.
            Kalman corrections use this box.
        age
            Time in seconds from the searched frame's capture timestamp to
            the latest submitted frame's capture timestamp.

        Returns
        -------
        An internal decision such as ACCEPTED or CONFIRMATION_PENDING.
        Replay and telemetry use its string value.
        """
        lost = self._status == Status.LOST
        response.record["score_threshold"] = self._score
        if job.detailed:
            response.record.update(appearance_threshold=self._appearance, freshness_threshold=self._freshness, age=age)

        # Even a weak FEAR box can help place the next YOLO search crop.
        self._remember_weak_hint(job, response, stabilized)
        fear_velocity = self._remember_fear_box(job.frame.time, stabilized)

        score_ok = box is not None and response.score is not None and response.score >= self._score
        overlap = 0.
        if box is not None and (lost or job.detailed):
            # Image-space overlap gates recovery. Motion distance is diagnostic.
            overlap = float(iou(box, job.estimate.geometry(job.frame.pose)[0]))
            if job.detailed:
                response.record["prediction_iou"] = overlap
                response.record["motion_distance"] = job.estimate.distance_squared(stabilized)

        if score_ok and not lost and self._detect_fear_jump(job.frame.time, stabilized, response, detailed=job.detailed):
            response.record["reason"] = "tracker_jump"
            return _Decision.TRACKER_JUMP

        appearance = response.appearance if response.appearance is not None else -1.
        recovery_ok = (age <= self._freshness and appearance >= self._appearance
                       and overlap >= params.RECOVERY_CONFIRMATION_IOU)
        if score_ok and (not lost or recovery_ok):
            return self._accept_track(job, response, box, stabilized)

        if response.error is not None:
            reason = "inference_error"
        elif box is None:
            reason = "invalid_box"
        elif not score_ok:
            reason = "low_confidence"
        elif age > self._freshness:
            reason = "stale_confirmation"
        elif overlap < params.RECOVERY_CONFIRMATION_IOU:
            reason = "recovery_iou_low"
        else:
            reason = "appearance_below_threshold"

        self._reject_track(job, response, reason, stabilized, fear_velocity)
        return _Decision.CONFIRMATION_REJECTED if score_ok else _Decision.LOW_SCORE_OR_INVALID

    def _reject_track(self, job, response: _InferenceResponse, reason, stabilized, fear_velocity):
        self._rejections += 1
        lost = self._status == Status.LOST
        if job.detailed:
            response.record["rejections"] = self._rejections
            if lost:
                response.record["recovery_iou_threshold"] = params.RECOVERY_CONFIRMATION_IOU
        response.record["reason"] = reason
        score = response.score
        early_yolo = (params.LOW_FEAR_SCORE_TRIGGERS_YOLO and reason == "low_confidence"
                      and score is not None and isfinite(score))
        if early_yolo:
            # Preserve the low-score location before the transition schedules YOLO.
            self._fear_search_anchor = (job.frame.time, stabilized, fear_velocity)
        if lost or early_yolo or self._rejections >= params.MAX_REJECTIONS:
            self._lost(reason)
        else:
            self._set_status(Status.COASTING)

    def _accept_track(self, job, response: _InferenceResponse, box, stabilized) -> _Decision:
        lost = self._status == Status.LOST
        self._estimate = job.estimate.correct(stabilized)
        self._measurement = job.frame.id
        self._rejections = 0
        self._weak_observation = self._weak_hint = None
        if lost:
            # The first confirmation updates Kalman while the target is still lost.
            self._confirmations += 1
            if self._confirmations < params.CONFIRMATIONS:
                self._detector_turn = False
                return _Decision.CONFIRMATION_PENDING
            # Promote the new search template only after recovery is confirmed.
            self._template = job.id
            self._jump_anchor = None
        appearance = response.appearance
        if appearance is not None and isfinite(appearance):
            self._accepted_fear = [*self._accepted_fear[-1:], (job.frame.time, stabilized, appearance)]
        else:
            self._accepted_fear.clear()
        self._trusted, self._reference = job.id, box
        self._set_status(Status.TRACKING)
        if lost:
            logger.info("Tracking recovered for target {} at frame {}", self._target, job.frame.id)
        return _Decision.ACCEPTED

    def drop_pending(self):
        with self._condition:
            dropped = self._inbox.drop_pending()
            if dropped is not None:
                self._emit("pending_frame_dropped", frame_id=dropped.id)
            self._condition.notify_all()

    def wait_ready(self, timeout: float | None = None) -> bool:
        if timeout is None:
            timeout = self._startup_seconds + params.WORKER_EXIT_GRACE_SECONDS
        with self._condition:
            self._condition.wait_for(lambda: self._closed or (self._ready and not self._stalled)
                                     or (self._stalled and not self._replace), timeout=timeout)
            return self._ready and not self._stalled and not self._closed

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: self._closed or self._stalled or (self._ready and
                    self._active is None and not self._inbox.has_work(initialized=self._estimate is not None)),
                timeout=timeout,
            )

    def _read(self, connection, replacing):
        event, value = connection.recv()
        if event not in ("ready", "fatal", "started", "result"):
            raise RuntimeError(f"Unexpected inference worker event: {event!r}")
        if event == "result" and (not isinstance(value, dict) or "box" not in value):
            raise RuntimeError("Inference worker returned an invalid result")
        with self._condition:
            if event == "ready":
                self._ready = True
                self._started = None
                if replacing:
                    self._reset()
                    self._replace = self._stalled = False
                    self._emit("worker_restarted", target_id=self._target)
                logger.info("Replacement inference worker ready" if replacing else "Inference worker ready")
            elif event == "fatal":
                raise RuntimeError(value)
            elif event == "started":
                self._started = value if self._clock is monotonic else self._clock()
                self._emit("inference_started", job_id=self._active.id, frame_id=self._active.frame.id,
                           engine=self._active.mode.value)
            elif event == "result":
                self._watchdog()
                job = self._active
                if self._log is not None:
                    elapsed_ms = None if self._started is None else (self._clock()-self._started)*1000
                status_before = self._status
                response = _InferenceResponse.from_record(value)
                if response.error is not None:
                    logger.error("Inference job {} at frame {} ({}) failed: {}",
                                 job.id, job.frame.id, job.mode, response.error)
                decision = self._commit(job, response)
                reason = value.get("reason", decision.value)
                if job.detailed and decision in (
                    _Decision.EXPIRED, _Decision.DISCARDED, _Decision.NO_MATCH,
                    _Decision.CONFIRMATION_REJECTED, _Decision.LOW_SCORE_OR_INVALID,
                ):
                    logger.debug("Inference job {} at frame {} ({}): {}", job.id, job.frame.id,
                                 job.mode, reason)
                frame = job.frame
                self._submission_policy.committed(self, frame, status_before, reason)
                detail = dict(job_id=job.id, frame_id=frame.id, target_id=frame.target,
                              engine=job.mode.value, decision=decision.value, **value)
                if job.detailed:
                    detail.update(pose_frame=frame.pose_frame,
                                  pose_age=None if frame.pose_time is None else frame.time-frame.pose_time)
                if job.frame.target == self._target:
                    self._last_decision = detail
                    if job.mode is JobMode.TRACK and decision not in (_Decision.EXPIRED, _Decision.DISCARDED):
                        self._last_tracker_decision = detail
                if self._log is not None:
                    self._emit("inference_finished", job_id=job.id, frame_id=frame.id, duration_ms=elapsed_ms)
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
                logger.opt(exception=True).error("Inference worker {} failed: {}",
                                                 "runtime" if self._ready else "startup", error)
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
                        logger.warning("Terminating inference worker PID {}", process.pid)
                        process.terminate()
                        process.join(params.WORKER_TERMINATE_GRACE_SECONDS)
                    if process.is_alive():
                        logger.warning("Killing inference worker PID {}", process.pid)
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
                if self._closed or (self._replace and not replacing):
                    return
                if not self._ready and self._started is not None and self._clock()-self._started >= self._startup_seconds:
                    raise RuntimeError("Inference worker startup timed out")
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


def __getattr__(name):
    if name == "EdgeTracker":
        from .compat import EdgeTracker

        return EdgeTracker
    raise AttributeError(name)
