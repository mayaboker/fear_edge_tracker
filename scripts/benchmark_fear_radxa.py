"""Print FEAR latency and ground-truth IoU for the start of Car1 on Radxa."""
from contextlib import ExitStack, contextmanager
from ctypes import CDLL
from itertools import islice
from math import isfinite
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter_ns

import cv2
from loguru import logger

from fear_edge_tracker import parameters as params
from fear_edge_tracker.models import ModelFactory
from fear_edge_tracker.motion import iou, map_box

if __package__:
    from .benchmark_fear import FEAR_GRAPHS, NANOSECONDS_PER_MILLISECOND, summarize
else:
    from benchmark_fear import FEAR_GRAPHS, NANOSECONDS_PER_MILLISECOND, summarize

REPOSITORY = Path(__file__).resolve().parents[1]
STABILIZATION_STAGE = ("Stabilization", "stabilization_ns")
KALMAN_STAGE = ("Kalman", "kalman_ns")
STAGES = (
    ("Preprocessing", "preprocess_ns"),
    ("Inference", "inference_ns"),
    ("Postprocessing", "postprocess_ns"),
    ("Total", "track_total_ns"),
)


def load_annotations(path, frame_count):
    boxes = []
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(islice(stream, frame_count)):
            try:
                box = tuple(map(float, line.strip().split(",")))
            except ValueError as error:
                raise ValueError(f"Invalid Car1 ground-truth box at frame {frame_index}") from error
            if len(box) != 4 or not all(map(isfinite, box)) or min(box[2:]) <= 0:
                raise ValueError(f"Invalid Car1 ground-truth box at frame {frame_index}")
            boxes.append(box)
    if len(boxes) < frame_count:
        raise ValueError(f"Missing Car1 ground truth at frame {len(boxes)}")
    return boxes


def collect_samples(capture, models, boxes, *, stabilize=None, kalman=None):
    if kalman is not None and stabilize is None:
        raise ValueError("Kalman search requires camera poses")
    ok, frame = capture.read()
    if not ok:
        raise ValueError("Could not read Car1 frame 0")
    seed = boxes[0]
    template = models.template(frame, seed)
    samples = []
    overlaps = []
    target_mask = seed
    for frame_index, truth in enumerate(boxes):
        if frame_index:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not read Car1 frame {frame_index}")
        search_box = seed
        extra_timing = {}
        if stabilize is not None:
            started = perf_counter_ns()
            pose = stabilize(frame_index, frame, target_mask)
            if kalman is None:
                search_box = map_box(seed, pose)
            extra_timing["stabilization_ns"] = perf_counter_ns() - started
        if kalman is not None:
            started = perf_counter_ns()
            search_box = kalman.predict(frame_index, seed, pose)
            prediction_ns = perf_counter_ns() - started

        predicted, score = models.track(frame, search_box, template)

        if kalman is not None:
            started = perf_counter_ns()
            kalman.correct(predicted, score, pose)
            extra_timing["kalman_ns"] = prediction_ns + (perf_counter_ns() - started)
        sample = dict(models.last_track_timing, **extra_timing)
        if extra_timing:
            sample["track_total_ns"] += sum(extra_timing.values())
        samples.append(sample)
        overlaps.append(iou(predicted, truth))
        target_mask = predicted
    return samples, overlaps


def format_summary(samples, overlaps, threshold, *, stages=STAGES):
    fields = tuple(field for _, field in stages)
    warm = summarize(samples[1:], fields=fields)
    warm_overlaps = overlaps[1:]
    count = len(warm_overlaps)
    successes = sum(overlap >= threshold for overlap in warm_overlaps)
    lines = [
        f"RK3588 FEAR search · Car1 frames 0–{len(samples)-1}",
        f"{'Stage':<16} {'Cold frame 0':>14} {'Warm median':>14}",
    ]
    for label, field in stages:
        cold_ms = samples[0][field] / NANOSECONDS_PER_MILLISECOND
        warm_ms = warm["stages"][field.removesuffix("_ns")]["median_ms"]
        lines.append(f"{label:<16} {cold_ms:>11.3f} ms {warm_ms:>11.3f} ms")
    lines.append(f"Ground truth, frames 1–{count} · mean IoU {mean(warm_overlaps):.3f} · "
                 f"IoU ≥ {threshold:.2f} on {successes}/{count} frames ({successes/count:.1%})")
    return "\n".join(lines)


def benchmark(repository, *, stabilizer_factory=None, kalman_factory=None):
    frame_count = params.FEAR_RADXA_BENCHMARK_FRAMES
    annotations = repository / "data/anno/UAV123_10fps/car1_1.txt"
    boxes = load_annotations(annotations, frame_count)
    with ExitStack() as resources:
        capture = cv2.VideoCapture(str(repository / "data/car1.mp4"))
        resources.callback(capture.release)
        models = ModelFactory(repository / "models/rknn", "rknn", graphs=FEAR_GRAPHS)(track_timing=True)
        resources.callback(models.close)
        fps = capture.get(cv2.CAP_PROP_FPS)
        stabilize = None if stabilizer_factory is None else stabilizer_factory(fps)
        kalman = None if kalman_factory is None else kalman_factory(fps)
        return collect_samples(capture, models, boxes, stabilize=stabilize, kalman=kalman)


@contextmanager
def quiet_runtime():
    """Keep native RKNN SDK diagnostics out of the end-of-run summary."""
    flush_native = CDLL(None).fflush
    flush_native(None)
    with ExitStack() as resources:
        sink = resources.enter_context(open(os.devnull, "w", encoding="utf-8"))
        for stream in (sys.stdout, sys.stderr):
            stream.flush()
        for fd in (1, 2):
            original = os.dup(fd)
            resources.callback(os.close, original)
            resources.callback(os.dup2, original, fd)
            os.dup2(sink.fileno(), fd)
        try:
            yield
        finally:
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
            flush_native(None)


def main(*, stabilizer_factory=None, kalman_factory=None):
    logger.configure(handlers=[{"sink": sys.stderr, "level": "ERROR"}])
    try:
        with quiet_runtime():
            samples, overlaps = benchmark(REPOSITORY, stabilizer_factory=stabilizer_factory,
                                          kalman_factory=kalman_factory)
        stages = STAGES
        if kalman_factory is not None:
            stages = (KALMAN_STAGE, *stages)
        if stabilizer_factory is not None:
            stages = (STABILIZATION_STAGE, *stages)
        print(format_summary(samples, overlaps, params.FEAR_RADXA_BENCHMARK_SUCCESS_IOU, stages=stages))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        logger.error("Radxa FEAR benchmark failed: {}", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
