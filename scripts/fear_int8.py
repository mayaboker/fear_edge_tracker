"""Build and compare FEAR W8A8 graphs on the RK3588 simulator."""

from contextlib import ExitStack, chdir
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from fear_edge_tracker import parameters as params
from fear_edge_tracker.models import build_rk3588_fp16, decode_fear, fear_crop
from fear_edge_tracker.motion import iou

CALIBRATION_END_FRAME = 300
SAMPLES_PER_SPLIT = 100
WARMUP_ROUNDS = 3
FEAR_GRAPHS = ("fear_template", "fear_search")


def sample_pairs(video, log):
    """Pair each search with a prior target observation from the same split."""
    with log.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    published = {r["frame_id"]: r for r in records if r["event"] == "result_published"}
    candidates = [r for r in records if r["event"] == "measurement_decision"
                  and r["decision"] in ("seeded", "accepted", "detector_correction", "confirmation_pending")
                  and r.get("box") is not None]
    splits = []
    for before_boundary in (True, False):
        selected = [r for r in candidates if (r["frame_id"] < CALIBRATION_END_FRAME) == before_boundary]
        pairs = [(previous, current) for previous, current in zip(selected, selected[1:])
                 if previous["target_id"] == current["target_id"] and current["engine"] == "track"
                 and published[current["frame_id"]]["box"] is not None]
        if not pairs:
            raise ValueError("Expected usable tracking observations in both Car1 frame ranges")
        indices = np.linspace(0, len(pairs)-1, min(len(pairs), SAMPLES_PER_SPLIT), dtype=int)
        splits.append([pairs[i] for i in indices])

    template_boxes = {a["frame_id"]: a["box"] for pairs in splits for a, _ in pairs}
    search_boxes = {b["frame_id"]: published[b["frame_id"]]["box"] for pairs in splits for _, b in pairs}
    needed = template_boxes.keys() | search_boxes.keys()
    templates, searches = {}, {}
    capture = cv2.VideoCapture(str(video))
    try:
        for frame_id in range(max(needed)+1):
            if frame_id not in needed:
                if not capture.grab():
                    raise ValueError(f"Video ended before frame {frame_id}")
                continue
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame_id}")
            if frame_id in template_boxes:
                templates[frame_id], _ = fear_crop(image, template_boxes[frame_id],
                                                   params.TEMPLATE_SIZE, params.TEMPLATE_CONTEXT)
            if frame_id in search_boxes:
                searches[frame_id] = fear_crop(image, search_boxes[frame_id],
                                               params.SEARCH_SIZE, params.SEARCH_CONTEXT)
    finally:
        capture.release()

    return [
        [(a["frame_id"], b["frame_id"], templates[a["frame_id"]], *searches[b["frame_id"]])
         for a, b in pairs]
        for pairs in splits
    ]


def dataset(directory, name, rows):
    manifest = directory / f"{name}.txt"
    with manifest.open("w", encoding="utf-8") as stream:
        for row_index, tensors in enumerate(rows):
            paths = []
            for input_index, tensor in enumerate(tensors):
                path = directory / f"{name}-{row_index}-{input_index}.npy"
                np.save(path, np.ascontiguousarray(tensor, dtype=np.float32), allow_pickle=False)
                paths.append(path.name)
            stream.write(" ".join(paths) + "\n")
    return manifest


def build_int8(stack, graph, manifest):
    from rknn.api import RKNN

    model = RKNN(verbose=True, verbose_file=str(manifest.with_suffix(".compiler.log")))
    stack.callback(model.release)
    checked(model.config(target_platform=params.RKNN_TARGET_PLATFORM, quantized_dtype="w8a8"),
            graph, "config")
    checked(model.load_onnx(model=str(graph)), graph, "load ONNX")
    checked(model.build(do_quantization=True, dataset=str(manifest)), graph, "build W8A8")
    checked(model.init_runtime(), graph, "initialize simulator")
    return model


def checked(status, graph, operation):
    if status != 0:
        raise RuntimeError(f"{graph}: {operation} failed ({status})")


def infer(model, *inputs):
    start = perf_counter()
    values = model.inference(inputs=list(inputs), data_format=["nchw"] * len(inputs))
    elapsed = (perf_counter()-start)*1000
    if not values or any(not np.isfinite(value).all() for value in values):
        raise RuntimeError("FEAR simulator returned missing or nonfinite tensors")
    return values, elapsed


def compare(fp16, int8, samples):
    for _ in range(WARMUP_ROUNDS):
        _, _, image, search, _ = samples[0]
        for template, tracker in (fp16, int8):
            features, _ = infer(template, image)
            infer(tracker, search, features[0])
    results = []
    for _, frame_id, image, search, geometry in samples:
        outputs = []
        for template, tracker in (fp16, int8):
            features, template_ms = infer(template, image)
            tensors, search_ms = infer(tracker, search, features[0])
            outputs.append((features[0].shape, *decode_fear(*tensors, geometry), template_ms, search_ms))
        reference, quantized = outputs
        if reference[0] != quantized[0]:
            raise RuntimeError(f"Template shape changed at frame {frame_id}")
        results.append((frame_id, iou(reference[1], quantized[1]), reference[2], quantized[2],
                        *reference[3:], *quantized[3:]))
    data = np.asarray(results)
    return {
        "held_out_frame_ids": data[:, 0].astype(int).tolist(),
        "box_iou_median": float(np.median(data[:, 1])),
        "box_iou_p05": float(np.percentile(data[:, 1], 5)),
        "confidence_delta_abs_median": float(np.median(abs(data[:, 2]-data[:, 3]))),
        "confidence_threshold": params.TRACKER_SCORE,
        "threshold_changes": data[(data[:, 2] >= params.TRACKER_SCORE) !=
                                  (data[:, 3] >= params.TRACKER_SCORE), 0].astype(int).tolist(),
        "latency_ms_median_p95": {name: np.percentile(data[:, i], [50, 95]).tolist()
                                  for i, name in enumerate(("fp16_template", "fp16_search",
                                                            "int8_template", "int8_search"), start=4)},
    }


def convert_fear_int8(args, models, digest):
    calibration, held_out = sample_pairs(args.video, args.log)
    graphs = [models / "onnx" / f"{name}.onnx" for name in FEAR_GRAPHS]
    output = models / "rknn-int8"
    if output.exists():
        raise FileExistsError(f"Move the prior export aside before rebuilding: {output}")
    with tempfile.TemporaryDirectory(prefix=".fear-int8-", dir=models) as temporary, ExitStack() as stack:
        directory = Path(temporary)
        template_manifest = dataset(directory, "template", ((image,) for _, _, image, _, _ in calibration))
        with chdir(directory):
            template = build_int8(stack, graphs[0], template_manifest)
        search_manifest = dataset(directory, "search", ((search, infer(template, image)[0][0])
                                                         for _, _, image, search, _ in calibration))
        with chdir(directory):
            search = build_int8(stack, graphs[1], search_manifest)
        fp16 = []
        for graph in graphs:
            model = build_rk3588_fp16(graph)
            fp16.append(model)
            stack.callback(model.release)
            checked(model.init_runtime(), graph, "initialize FP16 simulator")
        report = compare(fp16, (template, search), held_out)
        report.update(toolkit_version=version("rknn-toolkit2"),
                      source_sha256={p.name: digest(p) for p in (*graphs, args.video, args.log)},
                      calibration_frame_pairs=[[a, b] for a, b, *_ in calibration])
        staged = directory / "export"
        staged.mkdir()
        for name, model in zip(FEAR_GRAPHS, (template, search), strict=True):
            checked(model.export_rknn(str(staged / f"{name}.rknn")), name, "export")
        report["artifact_bytes"] = {path.name: path.stat().st_size for path in staged.glob("*.rknn")}
        for name in ("template", "search"):
            compiler_log = directory / f"{name}.compiler.log"
            if compiler_log.is_file():
                compiler_log.replace(staged / compiler_log.name)
        (staged / "comparison.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        staged.rename(output)
    print(f"FEAR INT8 pair and comparison written to {output}")
