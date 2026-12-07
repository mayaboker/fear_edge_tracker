"""Payloads produced only for opt-in diagnostic capture."""
from dataclasses import asdict


def publication_record(frame, result):
    return dict(pose_frame=frame.pose_frame,
                pose_age=None if frame.pose_time is None else frame.time-frame.pose_time,
                **asdict(result))


def candidate_record(box, detection, fallback, mode):
    return dict(box=box, score=detection.score, class_id=detection.class_id,
                fallback=fallback, crop_mode=mode)
