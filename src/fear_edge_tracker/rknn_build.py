"""Build FP16 RKNN graphs for export and simulation."""
from . import parameters as params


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
