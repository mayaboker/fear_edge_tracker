"""ONNX Runtime CPU inference."""
from .. import parameters as params


class OnnxEngine:
    def __init__(self, directory, graphs):
        import onnxruntime as ort

        self._sessions = {}
        try:
            for graph in graphs:
                path = directory / f"{graph}.onnx"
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

    def run(self, graph, *inputs):
        session = self._sessions[graph]
        names = (node.name for node in session.get_inputs())
        return session.run(None, dict(zip(names, inputs, strict=True)))

    def close(self):
        self._sessions.clear()
