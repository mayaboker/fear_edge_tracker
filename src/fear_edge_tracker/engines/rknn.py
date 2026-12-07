"""RKNN Lite device inference."""
from contextlib import ExitStack


class RknnEngine:
    def __init__(self, directory, graphs):
        from rknnlite.api import RKNNLite

        self._sessions = {}
        self._resources = ExitStack()
        try:
            for graph in graphs:
                path = directory / f"{graph}.rknn"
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

    def run(self, graph, *inputs):
        return self._sessions[graph].inference(
            inputs=list(inputs), data_format=["nchw"] * len(inputs)
        )

    def close(self):
        self._sessions.clear()
        self._resources.close()
