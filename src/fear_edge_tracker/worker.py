"""Inference subprocess protocol and recovery candidate selection."""
from dataclasses import dataclass
from enum import StrEnum
import time
import numpy as np
from . import parameters as params
from .motion import map_box, recovery_geometry
from .telemetry.records import candidate_record


class JobMode(StrEnum):
    SEED = "seed"
    TRACK = "track"
    DETECT = "detect"


@dataclass
class Job:
    id: int
    frame: object
    mode: JobMode
    estimate: object
    reference: object
    template_id: int | None
    trusted_id: int | None
    weak_hint: object
    fear_search: object = None
    jump_recovery: bool = False
    recovery_crop_scale: int = 1
    detailed: bool = True


def similarity(a, b):
    a, b = a.ravel(), b.ravel()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a, b)/norm) if norm > 0 else -1.


def recovery_regions(job, *, include_retry=False):
    frame = job.frame
    height, width = frame.image.shape[:2]
    box, sigma, velocity = job.estimate.geometry(frame.pose)
    modes = [("primary", box, velocity)]
    if job.jump_recovery:
        box, velocity = job.fear_search
        modes = [("tracker_jump", box, velocity)]
    elif job.fear_search is not None:
        anchor, measured_velocity = job.fear_search
        modes.insert(0, ("fear_low_score", anchor, (0., 0.) if measured_velocity is None else measured_velocity))
    if include_retry:
        modes.append(("expanded", box, velocity))
    if job.weak_hint is not None and not job.jump_recovery:
        modes.append(("weak_fear_hint", job.weak_hint, (0., 0.)))
    regions = []
    for mode, anchor, direction in modes:
        crop, motion = recovery_geometry(anchor, sigma, direction, job.reference, width, height,
                                         retry=mode == "expanded",
                                         weak_hint=mode == "weak_fear_hint", scale=job.recovery_crop_scale)
        if crop is not None:
            regions.append(dict(box=crop, fallback=mode in ("fear_low_score", "weak_fear_hint"),
                                mode=mode, motion=motion, velocity_px_per_s=tuple(map(float, direction))))
    return regions


def clipped_edges(box, crop, reference):
    tolerance = params.RECOVERY_EDGE_TOLERANCE_PX
    minimum = params.RECOVERY_EDGE_MIN_DIMENSION_RATIO
    edges = []
    for start, size, extent, ref in zip(box[:2], box[2:], crop[2:], reference[2:]):
        trailing = extent-start-size
        if size < ref*minimum and min(start, trailing) <= tolerance:
            edges.append(-1 if start < trailing else 1)
        else:
            edges.append(0)
    return tuple(edges)


def expand_toward_edges(region, primary, edges, width, height):
    x, y, w, h = region["box"]
    starts = []
    for start, size, before, prior_size, direction, limit in zip(
        (x, y), (w, h), primary[:2], primary[2:], edges, (width, height)
    ):
        if direction > 0:
            start = before
        elif direction < 0:
            start = before+prior_size-size
        starts.append(max(0, min(start, limit-size)))
    return dict(region, box=(*starts, w, h), clipped_edges=edges)


def detect(backend, job, templates, appearance, gap):
    frame = job.frame
    regions = recovery_regions(job, include_retry=True)
    diagnostics = [] if job.detailed else None
    attempted = []
    inverse = np.linalg.inv(frame.pose)
    clipped = None
    for region in regions:
        crop, fallback, mode = region["box"], region["fallback"], region["mode"]
        if mode == "expanded":
            if clipped is None:
                continue
            region = expand_toward_edges(region, attempted[-1]["box"], clipped[1],
                                         frame.image.shape[1], frame.image.shape[0])
            crop = region["box"]
            if crop == attempted[-1]["box"]:
                continue
        if mode == "weak_fear_hint" and any(crop == tried["box"] for tried in attempted):
            continue
        attempted.append(region)
        x, y, w, h = crop
        eligible = []
        for detection in backend.detect(frame.image[y:y+h, x:x+w]):
            dx, dy, dw, dh = detection.box
            candidate = (dx+x, dy+y, dw, dh)
            rw, rh = job.reference[2:]
            record = None
            if diagnostics is not None:
                record = candidate_record(candidate, detection, fallback, mode)
                diagnostics.append(record)
            if detection.class_id != frame.class_id:
                if record is not None:
                    record["reason"] = "class_mismatch"
                continue
            edges = clipped_edges(detection.box, crop, job.reference)
            if any(edges):
                if record is not None:
                    record.update(reason="clipped_candidate", clipped_edges=edges)
                if mode in ("primary", "tracker_jump") and (clipped is None or detection.score > clipped[0]):
                    clipped = (detection.score, edges)
                continue
            limit = params.RECOVERY_MAX_SIZE_RATIO
            if not (1/limit <= dw/rw <= limit and 1/limit <= dh/rh <= limit
                    and dw*dh >= params.RECOVERY_MIN_AREA_RATIO*rw*rh):
                if record is not None:
                    record["reason"] = "size_gate_failed"
                continue
            motion = job.estimate.accepts(map_box(candidate, inverse))
            if record is not None:
                record.update(motion=bool(motion), width_ratio=dw/rw, height_ratio=dh/rh)
            if not motion and min(dw/rw, dh/rh) < params.RECOVERY_OFF_MOTION_MIN_DIMENSION_RATIO:
                if record is not None:
                    record["reason"] = "off_motion_size_gate_failed"
                continue
            features = backend.template(frame.image, candidate)
            score = similarity(features, templates[job.trusted_id])
            if record is not None:
                record.update(appearance=score, reason="appearance_below_threshold" if score < appearance else "lower_rank")
            eligible.append((score, motion, detection.score, candidate, features, record))
        verified = sorted((item for item in eligible if item[0] >= appearance),
                          key=lambda item: item[0], reverse=True)
        info = {} if diagnostics is None else dict(search_crop=crop, search_crops=attempted,
                                                   candidates=diagnostics)
        selected = None
        selection_reason = "selected"
        if verified and (len(verified) == 1 or verified[0][0]-verified[1][0] >= gap):
            selected = verified[0]
        elif verified and not fallback and not job.jump_recovery:
            contenders = [item for item in verified if verified[0][0]-item[0] < gap]
            motion_matches = [item for item in contenders if item[1]]
            if len(motion_matches) == 1 and motion_matches[0][2] >= params.RECOVERY_MOTION_TIEBREAK_SCORE:
                selected = motion_matches[0]
                selection_reason = "selected_motion_tiebreak"
        if selected is not None:
            score, _, _, candidate, features, record = selected
            if record is not None:
                record["reason"] = selection_reason
            templates[job.id] = features
            return dict(info, box=candidate, appearance=score, template=True, reset=True)
        if diagnostics is not None and len(verified) > 1:
            for item in verified:
                item[-1]["reason"] = "ambiguous_appearance"
        if not verified and not fallback and not job.jump_recovery:
            matches = [item for item in eligible if item[1]]
            if len(matches) == 1 and matches[0][2] >= params.CONFIDENCE_FALLBACK_SCORE:
                if diagnostics is not None:
                    matches[0][-1]["reason"] = "selected_confidence_fallback"
                return dict(info, box=matches[0][3], template=False, reset=False)
    if diagnostics is None:
        return dict(box=None)
    return dict(box=None, candidates=diagnostics, search_crop=attempted[-1]["box"] if attempted else None,
                search_crops=attempted)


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
                if job.mode is JobMode.SEED:
                    templates[job.id] = backend.template(frame.image, frame.seed.box)
                    result = dict(box=frame.seed.box, template=True)
                elif job.mode is JobMode.DETECT:
                    result = detect(backend, job, templates, appearance, gap)
                else:
                    predicted, _, _ = job.estimate.geometry(frame.pose)
                    box, score = backend.track(frame.image, predicted, templates[job.template_id])
                    result = dict(box=box, score=float(score))
                    timing = getattr(backend, "last_track_timing", None)
                    if timing is not None:
                        result["fear_timing"] = dict(timing, template_refresh_ns=None)
                    if box is not None and len(box) == 4 and np.all(np.isfinite(box)) and min(box[2:]) > 0:
                        template_started = time.perf_counter_ns() if timing is not None else None
                        features = backend.template(frame.image, box)
                        if template_started is not None:
                            result["fear_timing"]["template_refresh_ns"] = time.perf_counter_ns() - template_started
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
