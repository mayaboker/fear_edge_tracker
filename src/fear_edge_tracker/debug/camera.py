"""Prepare synchronous camera poses for frame-exact replay."""
from time import monotonic

import cv2
import numpy as np
from loguru import logger

from .. import camera, parameters as params


class ReplayCameraMotion:
    """Prepare a pose synchronously from retained replay frames."""

    def __init__(self, emit):
        self._emit = emit
        self._fit_error_reported = False
        self._reference = None
        self._pose = (np.eye(3), None, None)

    def prepare(self, frame_id, capture_time, image, box, *, reseed=False):
        started = monotonic() if self._emit is not None else None
        if reseed:
            self._fit_error_reported = False
            self._reference = None
            self._pose = (np.eye(3), None, None)
        current = camera.sample(image, box)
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
                transform, inliers = camera.fit(self._reference[1], current)
            except cv2.error as error:
                if not self._fit_error_reported:
                    logger.warning("Replay camera fit failed at frame {}: {}", frame_id, error)
                    self._fit_error_reported = True
                if self._emit is not None:
                    self._emit("camera_motion_error", frame_id=frame_id, error=str(error))
            outcome = "held"
            if transform is not None:
                self._fit_error_reported = False
                self._pose = (transform @ self._pose[0], frame_id, capture_time)
                self._reference = (capture_time, current)
                outcome = "accepted"
        if started is not None:
            self._emit("camera_motion", frame_id=frame_id, inliers=inliers, outcome=outcome,
                       duration_ms=(monotonic()-started)*1000,
                       transform=None if transform is None else transform.tolist())
        return self._pose


