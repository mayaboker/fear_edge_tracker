"""Print Radxa FEAR timings including synchronous camera stabilization."""
from math import isfinite

from fear_edge_tracker.replay_camera import ReplayCameraMotion

if __package__:
    from .benchmark_fear_radxa import main
else:
    from benchmark_fear_radxa import main


class StabilizedSearch:
    """Estimate the current pose using synchronous camera compensation."""

    def __init__(self, fps):
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Car1 video must provide a positive frame rate")
        self._fps = fps
        self._camera = ReplayCameraMotion(emit=None)

    def __call__(self, frame_index, frame, target_mask):
        pose, _, _ = self._camera.prepare(frame_index, frame_index / self._fps, frame, target_mask)
        return pose


if __name__ == "__main__":
    raise SystemExit(main(stabilizer_factory=StabilizedSearch))
