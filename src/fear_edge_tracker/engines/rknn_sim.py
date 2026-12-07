"""RKNN Toolkit simulator inference."""
from contextlib import ExitStack

from ..rknn_build import build_rk3588_fp16


class RknnSimulatorEngine:
    def __init__(self, directory, graphs):
        self._sessions = {}
        self._resources = ExitStack()
        try:
            for graph in graphs:
                path = directory / f"{graph}.onnx"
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

    def run(self, graph, *inputs):
        return self._sessions[graph].inference(
            inputs=list(inputs), data_format=["nchw"] * len(inputs)
        )

    def close(self):
        self._sessions.clear()
        self._resources.close()
