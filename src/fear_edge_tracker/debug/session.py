"""Frame-exact inspection and loss gating for the debug flow."""
from dataclasses import replace

from ..edge import TrackerCore
from ..types import Status
from ..worker import JobMode, recovery_regions


class DebugSession:
    detailed = True

    def __init__(self):
        self.reset()

    def reset(self):
        self._frame = self._loss = None

    def published(self, tracker, frame, result, status_before):
        self._frame = frame
        self._loss = None
        if status_before != Status.LOST and result.status == Status.LOST:
            self._loss = dict(reason="measurement_timeout", age=result.measurement_age,
                              freshness_threshold=tracker._freshness)
            tracker._emit("debug_loss", frame_id=frame.id, target_id=frame.target, **self._loss)
        return self._loss is None

    def committed(self, tracker, frame, status_before, reason):
        if self._frame is frame and status_before != Status.LOST and tracker._status == Status.LOST:
            self._loss = dict(reason=reason)

    def snapshot(self, tracker, result, next_capture_time):
        """Inspect the last debug submission without scheduling additional inference."""
        with tracker._condition:
            frame = self._frame
            key = (result.target_id, result.frame_id)
            if frame is None or (frame.target, frame.id) != key or (tracker._target, tracker._latest_id) != key:
                return None
            estimate = tracker._estimate
            status = Status.STALLED if tracker._stalled else tracker._status
            view = replace(result, status=status)
            next_operation, previews, preview_crops = None, [], []
            if estimate is not None:
                box, sigma, _ = estimate.predict(frame.time).geometry(frame.pose)
                view = replace(view, box=box, position_std=sigma, measurement_frame=tracker._measurement,
                               measurement_age=frame.time-estimate.time)
                if status != Status.STALLED:
                    pose, pose_frame, pose_time = (
                        tracker._camera.pose() if tracker._camera else (frame.pose, frame.pose_frame, frame.pose_time)
                    )
                    preview_frame = replace(frame, time=next_capture_time, seed=None,
                                            pose=pose, pose_frame=pose_frame, pose_time=pose_time)
                    job = tracker._plan_job(preview_frame, 0)
                    next_operation = job.mode.value
                    if job.mode is JobMode.DETECT:
                        preview_crops = recovery_regions(job)
                        previews = [crop["box"] for crop in preview_crops]
                    else:
                        previews = [job.estimate.geometry(preview_frame.pose)[0]]
            detail = tracker._last_decision
            if detail is not None and (detail["target_id"], detail["frame_id"]) != (frame.target, frame.id):
                detail = None
            return dict(result=view, decision=detail, loss=self._loss,
                        next_operation=next_operation, previews=previews, preview_crops=preview_crops,
                        class_id=frame.class_id)


class DebugTracker(TrackerCore):
    """Use frame-exact submission and inspection for the entire debug session."""

    def __init__(self, *args, **kwargs):
        self._session = DebugSession()
        super().__init__(*args, **kwargs)

    def submit(self, frame_id, capture_time, frame, *, seed=None, camera_pose=None):
        return super().submit(frame_id, capture_time, frame, seed=seed, camera_pose=camera_pose,
                              policy=self._session)

    def debug_snapshot(self, result, next_capture_time):
        return self._session.snapshot(self, result, next_capture_time)
