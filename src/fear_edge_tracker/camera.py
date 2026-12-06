"""Optional latest-frame background rigid motion estimation."""
from threading import Condition, Thread
from time import monotonic
import cv2
import numpy as np
from loguru import logger

from . import parameters as params


def sample(image, box):
    height, width = image.shape[:2]
    scale = min(1., params.CAMERA_MAX_WIDTH/width)
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                      (max(1, round(width*scale)), max(1, round(height*scale))))
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(mask, (int(x*scale), int(y*scale)),
                      (int((x+w)*scale), int((y+h)*scale)), 0, -1)
    return gray, mask, scale


def fit(previous, current):
    gray, mask, scale = previous
    new, new_mask, _ = current
    if new.shape != gray.shape:
        return None, 0
    points = cv2.goodFeaturesToTrack(gray, params.CAMERA_MAX_FEATURES, params.CAMERA_FEATURE_QUALITY,
                                     params.CAMERA_FEATURE_SPACING, mask=mask)
    if points is None:
        return None, 0
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(gray, new, points, None)
    if tracked is None or status is None:
        return None, 0
    old, new = points[status.ravel() == 1, 0], tracked[status.ravel() == 1, 0]
    inside = (new >= 0).all(axis=1) & (new < np.array(gray.shape[::-1])).all(axis=1)
    old, new = old[inside], new[inside]
    xy = new.astype(int)
    outside = new_mask[xy[:, 1], xy[:, 0]] != 0
    old, new = old[outside], new[outside]
    if len(old) < params.CAMERA_MIN_INLIERS:
        return None, 0
    affine, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC)
    count = int(inliers.sum()) if inliers is not None else 0
    if affine is None or count < max(params.CAMERA_MIN_INLIERS, len(old)*params.CAMERA_MIN_INLIER_FRACTION):
        return None, count
    rotation = affine[:, :2]
    magnitude = np.linalg.norm(rotation[:, 0])
    if magnitude <= 0:
        return None, count
    rotation = rotation/magnitude
    translation = new[inliers.ravel() != 0].mean(axis=0)-rotation @ old[inliers.ravel() != 0].mean(axis=0)
    return np.vstack((np.column_stack((rotation, translation/scale)), [0., 0., 1.])), count


class ReplayCameraMotion:
    """Prepare a pose synchronously from retained replay frames."""

    def __init__(self, emit):
        self._emit = emit
        self._fit_error_reported = False
        self._reference = None
        self._pose = (np.eye(3), None, None)

    def prepare(self, frame_id, capture_time, image, box, *, reseed=False):
        started = monotonic()
        if reseed:
            self._fit_error_reported = False
            self._reference = None
            self._pose = (np.eye(3), None, None)
        current = sample(image, box)
        transform, inliers = None, 0
        if self._reference is None:
            self._reference = (capture_time, current)
            self._pose = (np.eye(3), frame_id, capture_time)
            outcome = "reference"
        elif capture_time-self._reference[0] > params.CAMERA_MAX_GAP_SECONDS:
            self._reference = (capture_time, current)
            outcome = "reference_after_gap"
        else:
            try:
                transform, inliers = fit(self._reference[1], current)
            except cv2.error as error:
                if not self._fit_error_reported:
                    logger.warning("Replay camera fit failed at frame {}: {}", frame_id, error)
                    self._fit_error_reported = True
                self._emit("camera_motion_error", frame_id=frame_id, error=str(error))
            outcome = "held"
            if transform is not None:
                self._fit_error_reported = False
                self._pose = (transform @ self._pose[0], frame_id, capture_time)
                self._reference = (capture_time, current)
                outcome = "accepted"
        self._emit("camera_motion", frame_id=frame_id, inliers=inliers, outcome=outcome,
                   duration_ms=(monotonic()-started)*1000,
                   transform=None if transform is None else transform.tolist())
        return self._pose


class CameraMotion:
    def __init__(self, emit):
        self._emit = emit
        self._condition = Condition()
        self._closed = False
        self._pending = None
        self._generation = 0
        self._pose = (np.eye(3), None, None)
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def reset(self):
        with self._condition:
            self._generation += 1
            self._pending = None
            self._pose = (np.eye(3), None, None)

    def pose(self):
        with self._condition:
            return self._pose

    def offer(self, frame, box):
        with self._condition:
            self._pending = (self._generation, frame, box)
            self._condition.notify()

    def _run(self):
        previous = None
        generation = -1
        capture = 0.
        fit_error_reported = False
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                current_generation, frame, box = self._pending
                self._pending = None
            if generation != current_generation:
                generation, previous = current_generation, None
                fit_error_reported = False
            dt = frame.time-capture
            if previous is not None and dt < 1/params.CAMERA_MAX_RATE_HZ:
                continue
            image = sample(frame.image, box)
            try:
                transform, count = fit(previous, image) if previous is not None and dt <= params.CAMERA_MAX_GAP_SECONDS else (None, 0)
            except cv2.error as error:
                transform, count = None, 0
                if not fit_error_reported:
                    logger.warning("Background camera fit failed at frame {}: {}", frame.id, error)
                    fit_error_reported = True
                self._emit("camera_motion_error", frame_id=frame.id, error=str(error))
            previous, capture = image, frame.time
            with self._condition:
                if generation == self._generation and transform is not None:
                    fit_error_reported = False
                    self._pose = (transform @ self._pose[0], frame.id, frame.time)
            self._emit("camera_motion", frame_id=frame.id, inliers=count,
                       transform=None if transform is None else transform.tolist())

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join()
