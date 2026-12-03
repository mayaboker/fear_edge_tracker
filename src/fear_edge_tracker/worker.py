"""Inference subprocess protocol and recovery candidate selection."""
from dataclasses import dataclass
import time
import numpy as np
from . import parameters as params
from .motion import map_box, recovery_crop


@dataclass
class Job:
    id: int
    frame: object
    mode: str
    estimate: object
    reference: object
    template_id: int | None
    trusted_id: int | None
    hint: object


def similarity(a, b):
    a, b = a.ravel(), b.ravel()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a, b)/norm) if norm > 0 else -1.


def recovery_regions(job):
    frame = job.frame
    height, width = frame.image.shape[:2]
    box, sigma, velocity = job.estimate.geometry(frame.pose)
    crops = [(False, recovery_crop(box, sigma, velocity, job.reference, width, height))]
    if job.hint is not None:
        crops.append((True, recovery_crop(job.hint, sigma, velocity, job.reference, width, height, hint=True)))
    return crops


def detect(backend, job, templates, appearance, gap):
    frame = job.frame
    crops = recovery_regions(job)
    diagnostics, attempted = [], []
    inverse = np.linalg.inv(frame.pose)
    for fallback, crop in crops:
        if crop is None:
            continue
        attempted.append(dict(box=crop, fallback=fallback))
        x, y, w, h = crop
        eligible = []
        for detection in backend.detect(frame.image[y:y+h, x:x+w]):
            dx, dy, dw, dh = detection.box
            candidate = (dx+x, dy+y, dw, dh)
            rw, rh = job.reference[2:]
            record = dict(box=candidate, score=detection.score, class_id=detection.class_id,
                          fallback=fallback)
            diagnostics.append(record)
            if detection.class_id != frame.class_id:
                record["reason"] = "class_mismatch"
                continue
            limit = params.RECOVERY_MAX_SIZE_RATIO
            if not (1/limit <= dw/rw <= limit and 1/limit <= dh/rh <= limit
                    and dw*dh >= params.RECOVERY_MIN_AREA_RATIO*rw*rh):
                record["reason"] = "size_gate_failed"
                continue
            features = backend.template(frame.image, candidate)
            score = similarity(features, templates[job.trusted_id])
            motion = job.estimate.accepts(map_box(candidate, inverse))
            record.update(appearance=score, motion=bool(motion), reason="appearance_below_threshold" if score < appearance else "lower_rank")
            eligible.append((score, motion, detection.score, candidate, features, record))
        verified = sorted((item for item in eligible if item[0] >= appearance),
                          key=lambda item: item[0], reverse=True)
        info = dict(search_crop=crop, search_crops=attempted, candidates=diagnostics)
        if verified and (len(verified) == 1 or verified[0][0]-verified[1][0] >= gap):
            score, _, _, candidate, features, record = verified[0]
            record["reason"] = "selected"
            templates[job.id] = features
            return dict(info, box=candidate, appearance=score, template=True, reset=True)
        if len(verified) > 1:
            for item in verified:
                item[-1]["reason"] = "ambiguous_appearance"
        if not verified and not fallback:
            matches = [item for item in eligible if item[1]]
            if len(matches) == 1 and matches[0][2] >= params.CONFIDENCE_FALLBACK_SCORE:
                matches[0][-1]["reason"] = "selected_confidence_fallback"
                return dict(info, box=matches[0][3], template=False, reset=False)
    return dict(box=None, candidates=diagnostics, search_crop=crops[-1][1], search_crops=attempted)


def run_worker(connection, factory, appearance, gap):
    backend = None
    try:
        backend = factory()
        connection.send(("ready", None))
        templates = {}
        while True:
            job = connection.recv()
            connection.send(("started", time.monotonic()))
            try:
                templates = {key: templates[key] for key in {job.template_id, job.trusted_id} if key is not None}
                frame = job.frame
                if job.mode == "seed":
                    templates[job.id] = backend.template(frame.image, frame.seed.box)
                    result = dict(box=frame.seed.box, template=True)
                elif job.mode == "detect":
                    result = detect(backend, job, templates, appearance, gap)
                else:
                    predicted, _, _ = job.estimate.geometry(frame.pose)
                    box, score = backend.track(frame.image, predicted, templates[job.template_id])
                    result = dict(box=box, score=float(score))
                    if box is not None and len(box) == 4 and np.all(np.isfinite(box)) and min(box[2:]) > 0:
                        features = backend.template(frame.image, box)
                        result["appearance"] = similarity(features, templates[job.trusted_id])
                        templates[job.id] = features
                connection.send(("result", result))
            except Exception as error:
                connection.send(("result", dict(box=None, error=f"{type(error).__name__}: {error}")))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception as error:
        connection.send(("fatal", f"{type(error).__name__}: {error}"))
    finally:
        if backend is not None:
            getattr(backend, "close", lambda: None)()
        connection.close()
