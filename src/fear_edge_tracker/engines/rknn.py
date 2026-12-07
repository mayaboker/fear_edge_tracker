"""RKNN Lite device inference."""
from contextlib import ExitStack
from time import perf_counter_ns


class RknnEngine:
    artifact_suffix = "rknn"
    runtime_distribution = "rknn-toolkit-lite2"

    def __init__(self, directory, graphs):
        from rknnlite.api import RKNNLite

        self._sessions = {}
        self._resources = ExitStack()
        try:
            for graph in graphs:
                path = directory / f"{graph}.{self.artifact_suffix}"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {graph} model at {path}")
                model = RKNNLite()
                self._resources.callback(model.release)
                self._sessions[graph] = model
                if model.load_rknn(str(path)) != 0 or model.init_runtime() != 0:
                    raise RuntimeError(f"Could not initialize {path}")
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
