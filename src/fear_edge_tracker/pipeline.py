"""Frame packets and the inference inbox owned by the tracker condition."""
from dataclasses import dataclass

import numpy as np

from .types import Detection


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
    detailed: bool = False


class InferenceInbox:
    """Protect the seed and retain only the newest ordinary frame."""

    def __init__(self):
        self.seed = None
        self.pending = None

    def offer(self, frame):
        if frame.seed is not None:
            self.seed = frame
            return None
        replaced, self.pending = self.pending, frame
        return replaced

    def drop_pending(self):
        frame, self.pending = self.pending, None
        return frame

    def take(self, *, initialized):
        if self.seed is not None:
            frame, self.seed = self.seed, None
            return frame
        return self.drop_pending() if initialized else None

    def has_work(self, *, initialized):
        return self.seed is not None or (initialized and self.pending is not None)


class SubmissionPolicy:
    """Ordinary submissions can be offered as soon as they are published."""

    detailed = False

    def published(self, tracker, frame, result, status_before):
        return True

    def committed(self, tracker, frame, status_before, reason):
        pass

    def reset(self):
        pass


PRODUCTION_SUBMISSION = SubmissionPolicy()
