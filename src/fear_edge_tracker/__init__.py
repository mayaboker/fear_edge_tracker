"""FEAR Edge Tracker public API."""
from . import parameters
from .compat import EdgeTracker
from .motion import Box as BoundingBox
from .types import Detection, Status, TrackingResult

__all__ = ["BoundingBox", "Detection", "EdgeLog", "EdgeTracker", "Status", "TrackingResult", "parameters"]

def __getattr__(name):
    if name == "EdgeLog":
        from .telemetry.jsonl import EdgeLog

        return EdgeLog
    raise AttributeError(name)
