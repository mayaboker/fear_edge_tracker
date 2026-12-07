"""Public immutable frame contracts."""
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from .motion import Box

class Status(StrEnum):
    """State reported for the current target selection."""

    # Waiting for the selected target's FEAR template to initialize.
    ACQUIRING = "acquiring"
    # Following the target with a fresh accepted measurement.
    TRACKING = "tracking"
    # Predicting after a rejection while below the loss threshold.
    COASTING = "coasting"
    # Searching for or confirming the target before resuming tracking.
    LOST = "lost"
    # The inference worker stalled or failed and needs replacement.
    STALLED = "stalled"


@dataclass(frozen=True)
class Detection:
    box: Box
    class_id: int
    score: float = 1.


@dataclass(frozen=True)
class TrackingResult:
    frame_id: int
    capture_time: float
    target_id: int
    box: Box | None
    status: Status
    measurement_frame: int | None
    measurement_age: float | None
    position_std: tuple[float, float] | None
    output_fps: float | None = None
    kalman_fps: float | None = None


class InferenceBackend(Protocol):
    """Worker-local inference methods using BGR images and pixel boxes."""

    def template(self, image: np.ndarray, box: Box) -> np.ndarray: ...

    def track(self, image: np.ndarray, prediction: Box,
              template: np.ndarray) -> tuple[Box | None, float]: ...

    def detect(self, image: np.ndarray) -> list[Detection]: ...
