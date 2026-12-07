"""ONNX Runtime CPU inference."""
from time import perf_counter_ns

from .. import parameters as params


class OnnxEngine:
    artifact_suffix = "onnx"
    runtime_distribution = "onnxruntime"

    def __init__(self, directory, graphs):
        import onnxruntime as ort

        self._sessions = {}
        try:
            for graph in graphs:
                path = directory / f"{graph}.{self.artifact_suffix}"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {graph} model at {path}")
                options = ort.SessionOptions()
                options.intra_op_num_threads = params.ONNX_THREADS
                self._sessions[graph] = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"]
                )
        except BaseException:
            self.close()
            raise

    def run(self, graph, *inputs, timing=None):
        session = self._sessions[graph]
        names = (node.name for node in session.get_inputs())
        feeds = dict(zip(names, inputs, strict=True))
        infer = session.run
        if timing is None:
            return infer(None, feeds)
        started = perf_counter_ns()
        values = infer(None, feeds)
        timing["runtime_call_ns"] = perf_counter_ns() - started
        return values

    def close(self):
        self._sessions.clear()
