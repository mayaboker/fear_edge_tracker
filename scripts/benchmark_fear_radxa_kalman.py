"""Print Radxa FEAR timings with camera stabilization and Kalman tracking."""
from math import isfinite

import numpy as np

from fear_edge_tracker import parameters as params
from fear_edge_tracker.motion import Estimate, map_box

if __package__:
    from .benchmark_fear_radxa import main
    from .benchmark_fear_radxa_stabilized import StabilizedSearch
else:
    from benchmark_fear_radxa import main
    from benchmark_fear_radxa_stabilized import StabilizedSearch


class KalmanSearch:
    """Keep the target estimate in stabilized coordinates between searches."""

    def __init__(self, fps):
        self._fps = fps
        self._estimate = None
        self._prediction = None

    def predict(self, frame_index, seed, pose):
        capture_time = frame_index / self._fps
        if self._estimate is None:
            self._estimate = Estimate.seed(capture_time, map_box(seed, np.linalg.inv(pose)))
        self._prediction = self._estimate.predict(capture_time)
        return self._prediction.geometry(pose)[0]

    def correct(self, box, score, pose):
        if score >= params.TRACKER_SCORE and all(map(isfinite, box)) and min(box[2:]) > 0:
            self._estimate = self._prediction.correct(map_box(box, np.linalg.inv(pose)))


if __name__ == "__main__":
    raise SystemExit(main(stabilizer_factory=StabilizedSearch, kalman_factory=KalmanSearch))
