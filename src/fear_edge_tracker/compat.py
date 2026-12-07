"""Public tracker and legacy opt-in debug calls."""
import numpy as np

from .edge import TrackerCore
from .pipeline import PRODUCTION_SUBMISSION
from .types import Detection, TrackingResult


class EdgeTracker(TrackerCore):
    """Public tracker with the legacy opt-in debug submission interface."""

    def submit(self, frame_id: int, capture_time: float, frame: np.ndarray, *,
               seed: Detection | None = None, debug: bool = False, camera_pose=None) -> TrackingResult:
        policy = self._debug_session() if debug else PRODUCTION_SUBMISSION
        return super().submit(frame_id, capture_time, frame, seed=seed, camera_pose=camera_pose,
                              policy=policy)

    def _debug_session(self):
        with self._condition:
            if not hasattr(self, "_legacy_debug_session"):
                from .debug.session import DebugSession

                self._legacy_debug_session = DebugSession()
            return self._legacy_debug_session

    def debug_snapshot(self, result, next_capture_time):
        session = getattr(self, "_legacy_debug_session", None)
        return None if session is None else session.snapshot(self, result, next_capture_time)
