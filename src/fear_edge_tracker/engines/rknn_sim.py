"""RKNN Toolkit simulator inference."""
from contextlib import ExitStack
from time import perf_counter_ns

from ..rknn_build import build_rk3588_fp16


class RknnSimulatorEngine:
    artifact_suffix = "onnx"
    runtime_distribution = "rknn-toolkit2"

    def __init__(self, directory, graphs):
        self._sessions = {}
        self._resources = ExitStack()
        try:
            for graph in graphs:
                path = directory / f"{graph}.{self.artifact_suffix}"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {graph} model at {path}")
                model = build_rk3588_fp16(path)
                self._resources.callback(model.release)
                self._sessions[graph] = model
                if model.init_runtime() != 0:
                    raise RuntimeError(f"{path}: RKNN simulator initialization failed")
        except BaseException:
            self.close()
            raise

    def run(self, graph, *inputs, timing=None):
        infer = self._sessions[graph].inference
        tensors = list(inputs)
        layouts = ["nchw"] * len(tensors)
        if timing is None:
            return infer(inputs=tensors, data_format=layouts)
        started = perf_counter_ns()
        values = infer(inputs=tensors, data_format=layouts)
        timing["runtime_call_ns"] = perf_counter_ns() - started
        return values

    def close(self):
        self._sessions.clear()
        self._resources.close()
