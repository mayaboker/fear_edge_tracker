"""Benchmark the FEAR search pipeline on a fixed headless workload."""
from contextlib import ExitStack
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter_ns
from uuid import uuid4

import click
import cv2
from loguru import logger
import numpy as np

from fear_edge_tracker import parameters as params
from fear_edge_tracker.models import ModelFactory

FEAR_GRAPHS = ("fear_template", "fear_search")
TIMING_FIELDS = ("preprocess_ns", "inference_ns", "runtime_call_ns", "postprocess_ns", "track_total_ns")
NANOSECONDS_PER_MILLISECOND = 1_000_000
P95_PERCENTILE = 95
SCHEMA_VERSION = 1


class CliParser:
    @staticmethod
    def parse():
        @click.command(help=__doc__)
        @click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
        @click.argument("seed_json", type=click.Path(exists=True, dir_okay=False, path_type=Path))
        @click.argument("engine", type=click.Choice(("onnx", "rknn", "rknn-sim")))
        @click.argument("model_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
        @click.argument("hardware_label")
        @click.argument("output_jsonl", type=click.Path(dir_okay=False, path_type=Path))
        def arguments(**values):
            return values

        return arguments(standalone_mode=False)


def load_seed(path):
    seed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(seed, dict) or type(seed.get("frame_id")) is not int or seed["frame_id"] != 0:
        raise ValueError("Seed JSON must select frame_id 0")
    box = seed.get("box")
    if (not isinstance(box, list) or len(box) != 4
            or any(type(value) not in (int, float) or not isfinite(value) for value in box)
            or min(box[2:]) <= 0):
        raise ValueError("Seed JSON must contain a finite [x, y, width, height] box with positive size")
    return tuple(box)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def collect_samples(capture, models, template, box):
    warmup_end = 2 + params.FEAR_BENCHMARK_WARMUP_FRAMES
    for frame_index in range(1, warmup_end + params.FEAR_BENCHMARK_MAX_FRAMES):
        ok, frame = capture.read()
        if not ok:
            break
        bbox, score = models.track(frame, box, template)
        if frame_index == 1 or frame_index >= warmup_end:
            yield dict(event="cold_search" if frame_index == 1 else "search",
                       frame_index=frame_index, bbox=bbox, score=score,
                       **{field: models.last_track_timing[field] for field in TIMING_FIELDS})


def summarize(samples, fields=TIMING_FIELDS):
    if not samples:
        raise ValueError("Video ended before any warm search frames could be measured")
    stages = {}
    for field in fields:
        values = [sample[field] for sample in samples]
        median, p95 = np.percentile(values, (50, P95_PERCENTILE)) / NANOSECONDS_PER_MILLISECOND
        stages[field.removesuffix("_ns")] = dict(median_ms=float(median), p95_ms=float(p95))
    return dict(event="summary", sample_count=len(samples), stages=stages)


def benchmark(video, seed_json, engine, model_dir, hardware_label, output_jsonl):
    if output_jsonl.exists():
        raise FileExistsError(f"Output already exists: {output_jsonl}")
    if not output_jsonl.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_jsonl.parent}")
    box = load_seed(seed_json)
    video_hash = sha256(video)
    with ExitStack() as resources:
        capture = cv2.VideoCapture(str(video))
        resources.callback(capture.release)
        ok, reference = capture.read()
        if not ok:
            raise ValueError(f"Could not read frame zero from {video}")
        height, width = reference.shape[:2]
        x, y, w, h = box
        if x >= width or y >= height or x + w <= 0 or y + h <= 0:
            raise ValueError("The seed box must intersect frame zero")

        factory = ModelFactory(model_dir, engine, graphs=FEAR_GRAPHS)
        started = perf_counter_ns()
        models = factory(track_timing=True)
        startup_ns = perf_counter_ns() - started
        resources.callback(models.close)
        started = perf_counter_ns()
        template = models.template(reference, box)
        template_ns = perf_counter_ns() - started
        samples = list(collect_samples(capture, models, template, box))
        summary = summarize(samples[1:])
        distribution = models.runtime_distribution
        try:
            runtime_version = version(distribution)
        except PackageNotFoundError:
            runtime_version = None
        metadata = dict(
            event="run", hardware_label=hardware_label, platform=platform.platform(),
            engine=engine, runtime_distribution=distribution, runtime_version=runtime_version,
            opencv_version=cv2.__version__, onnx_threads=params.ONNX_THREADS if engine == "onnx" else None,
            video_sha256=video_hash, seed_box=box, frame_size=[width, height],
            model_sha256={graph: sha256(path) for graph, path in models.artifact_paths.items()},
            warmup_frames=params.FEAR_BENCHMARK_WARMUP_FRAMES, startup_ns=startup_ns, template_ns=template_ns,
        )

    common = dict(schema_version=SCHEMA_VERSION, run_id=uuid4().hex)
    with output_jsonl.open("x", encoding="utf-8") as stream:
        for record in (metadata, *samples, summary):
            stream.write(json.dumps(dict(common, **record), allow_nan=False) + "\n")
    return summary


def main():
    try:
        arguments = CliParser.parse()
        if isinstance(arguments, int):
            return arguments
        summary = benchmark(**arguments)
    except (click.ClickException, OSError, ValueError, RuntimeError, ImportError, OverflowError) as error:
        logger.error("FEAR benchmark failed: {}", error)
        return 1
    logger.info("Wrote {} warm search samples to {}", summary["sample_count"], arguments["output_jsonl"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
