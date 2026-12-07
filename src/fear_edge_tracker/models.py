"""FEAR and VisDrone model pipelines."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from . import parameters as params
from .motion import clip
from .rknn_build import build_rk3588_fp16 as build_rk3588_fp16
from .types import Detection


@dataclass(frozen=True)
class ModelFactory:
    directory: Path
    engine: str = params.DEFAULT_ENGINE
    graphs: tuple[str, ...] = params.GRAPHS

    def __call__(self, *, track_timing=None):
        return Models(self.directory, self.engine, graphs=self.graphs, track_timing=track_timing)

    @staticmethod
    def _open_engine(directory, engine, graphs):
        if engine == "onnx":
            from .engines.onnx import OnnxEngine

            return OnnxEngine(directory, graphs)
        if engine == "rknn":
            from .engines.rknn import RknnEngine

            return RknnEngine(directory, graphs)
        if engine == "rknn-sim":
            from .engines.rknn_sim import RknnSimulatorEngine

            return RknnSimulatorEngine(directory, graphs)
        raise ValueError(f"Unknown inference engine {engine}")


class Models:
    def __init__(self, directory, engine, *, graphs=params.GRAPHS, track_timing=None):
        self._directory = Path(directory)
        self._graphs = tuple(graphs)
        self._runtime = ModelFactory._open_engine(self._directory, engine, self._graphs)
        self._track_timing = track_timing
        self.engine = engine
        self.last_track_timing = None

    @property
    def runtime_distribution(self):
        return self._runtime.runtime_distribution

    @property
    def artifact_paths(self):
        suffix = self._runtime.artifact_suffix
        return {graph: self._directory / f"{graph}.{suffix}" for graph in self._graphs}

    def _run(self, graph, *inputs, timing=None):
        values = self._runtime.run(graph, *inputs, timing=timing)
        if values is None or any(not np.isfinite(value).all() for value in values):
            raise RuntimeError(f"{graph} produced invalid output")
        return values

    def template(self, image, box):
        tensor, _ = fear_crop(image, box, params.TEMPLATE_SIZE, params.TEMPLATE_CONTEXT)
        return self._run("fear_template", tensor)[0]

    def track(self, image, prediction, template):
        self.last_track_timing = None
        timing_enabled = params.FEAR_TRACK_TIMING if self._track_timing is None else self._track_timing
        timing = {} if timing_enabled else None
        started = perf_counter_ns() if timing_enabled else 0
        tensor, geometry = fear_crop(image, prediction, params.SEARCH_SIZE, params.SEARCH_CONTEXT)
        preprocessed = perf_counter_ns() if timing_enabled else 0
        outputs = self._run("fear_search", tensor, template, timing=timing)
        inferred = perf_counter_ns() if timing_enabled else 0
        result = decode_fear(*outputs, geometry)
        if timing is not None:
            finished = perf_counter_ns()
            self.last_track_timing = dict(
                **timing,
                engine=self.engine,
                preprocess_ns=preprocessed-started,
                inference_ns=inferred-preprocessed,
                postprocess_ns=finished-inferred,
                track_total_ns=finished-started,
            )
        return result

    def detect(self, image):
        tensor, mapping = detector_input(image)
        return decode_visdrone(self._run("visdrone", tensor)[0], mapping, image.shape[:2])

    def find_target(self, image, class_id):
        """Return the highest-confidence detection of this class, if present."""
        candidates = (item for item in self.detect(image) if item.class_id == class_id)
        return max(candidates, key=lambda item: item.score, default=None)

    def close(self):
        self._runtime.close()


def fear_crop(image, box, size, context):
    x, y, w, h = box
    left, top = int(x-w*context), int(y-h*context)
    width, height = max(1, int(w*(1+2*context))), max(1, int(h*(1+2*context)))
    visible = clip((left, top, width, height), image.shape[1], image.shape[0])
    color = tuple(map(float, cv2.mean(image)[:3]))
    if visible is None or width*height > image.shape[0]*image.shape[1]*16:
        transform = np.array([[size/width, 0, -left*size/width],
                              [0, size/height, -top*size/height]], dtype=float)
        resized = cv2.warpAffine(image, transform, (size, size), borderValue=color)
    else:
        x, y, w, h = map(int, visible)
        padded = cv2.copyMakeBorder(image[y:y+h, x:x+w], y-top, top+height-y-h,
                                    x-left, left+width-x-w, cv2.BORDER_CONSTANT, value=color)
        resized = cv2.resize(padded, (size, size))
    rgb = resized[:, :, ::-1].astype(np.float32)/255.
    mean = np.asarray(params.FEAR_RGB_MEAN, dtype=np.float32)
    std = np.asarray(params.FEAR_RGB_STD, dtype=np.float32)
    return np.ascontiguousarray(((rgb-mean)/std).transpose(2, 0, 1)[None]), (left, top, width, height)


def decode_fear(regression, classification, geometry):
    if regression.shape != (1, 4, params.FEAR_SCORE_SIZE, params.FEAR_SCORE_SIZE) or classification.shape != (1, 1, params.FEAR_SCORE_SIZE, params.FEAR_SCORE_SIZE):
        raise ValueError("Unexpected FEAR search output shapes")
    scores = 1/(1+np.exp(-np.clip(classification[0, 0], -80, 80)))
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    l, t, r, b = regression[0, :, row, col]
    left, top, width, height = geometry
    xscale, yscale = width/params.SEARCH_SIZE, height/params.SEARCH_SIZE
    box = (round((col*params.FEAR_STRIDE-l)*xscale+left), round((row*params.FEAR_STRIDE-t)*yscale+top),
           max(params.FEAR_MIN_BOX_SIZE, round((l+r)*xscale)), max(params.FEAR_MIN_BOX_SIZE, round((t+b)*yscale)))
    return box, float(scores[row, col])


def detector_input(image):
    height, width = image.shape[:2]
    scale = min(params.DETECTOR_WIDTH/width, params.DETECTOR_HEIGHT/height)
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    x, y = (params.DETECTOR_WIDTH-w)//2, (params.DETECTOR_HEIGHT-h)//2
    canvas = np.full((params.DETECTOR_HEIGHT, params.DETECTOR_WIDTH, 3), params.DETECTOR_PADDING, np.uint8)
    canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h))
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)/255.
    return tensor, (x, y, w/width, h/height)


def decode_visdrone(output, mapping, shape):
    if output.shape != params.DETECTOR_OUTPUT_SHAPE:
        raise ValueError(f"Unexpected VisDrone output shape {output.shape}")
    data = output[0].T
    classes = data[:, 4:].argmax(axis=1)
    scores = data[np.arange(len(data)), 4+classes]
    px, py, sx, sy = mapping
    height, width = shape
    detections = []
    for class_id in range(params.DETECTOR_CLASS_COUNT):
        boxes, confidences = [], []
        for index in np.flatnonzero((classes == class_id) & (scores >= params.DETECTOR_CONFIDENCE)):
            cx, cy, w, h = data[index, :4]
            box = clip(((cx-w/2-px)/sx, (cy-h/2-py)/sy, w/sx, h/sy), width, height)
            if box is not None:
                boxes.append(tuple(map(float, box)))
                confidences.append(float(scores[index]))
        if boxes:
            selected = cv2.dnn.NMSBoxes(boxes, confidences, params.DETECTOR_CONFIDENCE, params.NMS_IOU)
            detections.extend(Detection(boxes[index], class_id, confidences[index]) for index in selected)
    return sorted(detections, key=lambda item: item.score, reverse=True)
