"""ONNX Runtime and RKNN Lite2 model adapters."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import parameters as params
from .motion import clip
from .types import Detection

def build_rk3588_fp16(path):
    """Build an RKNN graph for export or local simulation."""
    from rknn.api import RKNN

    model = RKNN(verbose=False)
    try:
        for operation, action in (
            ("configure", lambda: model.config(target_platform=params.RKNN_TARGET_PLATFORM,
                                              float_dtype=params.RKNN_FLOAT_DTYPE)),
            ("load ONNX", lambda: model.load_onnx(model=str(path))),
            ("build FP16", lambda: model.build(do_quantization=False)),
        ):
            if action() != 0:
                raise RuntimeError(f"{path}: RKNN {operation} failed")
        return model
    except BaseException:
        model.release()
        raise


@dataclass(frozen=True)
class ModelFactory:
    directory: Path
    engine: str = params.DEFAULT_ENGINE

    def __call__(self):
        return Models(Path(self.directory), self.engine)


class Models:
    def __init__(self, directory, engine, *, graphs=params.GRAPHS):
        if engine not in ("onnx", "rknn", "rknn-sim"):
            raise ValueError(f"Unknown inference engine {engine}")
        self.engine = engine
        self.sessions = {}
        extension = "onnx" if engine == "rknn-sim" else engine
        try:
            for graph in graphs:
                path = directory / f"{graph}.{extension}"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {graph} model at {path}")
                self.sessions[graph] = self._open(path)
        except BaseException:
            self.close()
            raise

    def _open(self, path):
        if self.engine == "onnx":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = params.ONNX_THREADS
            return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        if self.engine == "rknn-sim":
            model = build_rk3588_fp16(path)
            try:
                if model.init_runtime() != 0:
                    raise RuntimeError(f"{path}: RKNN simulator initialization failed")
                return model
            except BaseException:
                model.release()
                raise
        from rknnlite.api import RKNNLite
        model = RKNNLite()
        try:
            if model.load_rknn(str(path)) != 0 or model.init_runtime() != 0:
                raise RuntimeError(f"Could not initialize {path}")
        except BaseException:
            model.release()
            raise
        return model

    def _run(self, graph, *inputs):
        session = self.sessions[graph]
        if self.engine == "onnx":
            values = session.run(None, dict(zip((node.name for node in session.get_inputs()), inputs, strict=True)))
        else:
            values = session.inference(inputs=list(inputs), data_format=["nchw"]*len(inputs))
        if values is None or any(not np.isfinite(value).all() for value in values):
            raise RuntimeError(f"{graph} produced invalid output")
        return values

    def template(self, image, box):
        tensor, _ = fear_crop(image, box, params.TEMPLATE_SIZE, params.TEMPLATE_CONTEXT)
        return self._run("fear_template", tensor)[0]

    def track(self, image, prediction, template):
        tensor, geometry = fear_crop(image, prediction, params.SEARCH_SIZE, params.SEARCH_CONTEXT)
        return decode_fear(*self._run("fear_search", tensor, template), geometry)

    def detect(self, image):
        tensor, mapping = detector_input(image)
        return decode_visdrone(self._run("visdrone", tensor)[0], mapping, image.shape[:2])

    def close(self):
        if self.engine in ("rknn", "rknn-sim"):
            for session in self.sessions.values():
                session.release()
        self.sessions.clear()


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
