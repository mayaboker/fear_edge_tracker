"""Stage, export, and verify FEAR-XS and VisDrone models."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FEAR_URL = "https://github.com/PinataFarms/FEARTracker.git"
MOBILE_URL = "https://github.com/facebookresearch/mobile-vision.git"
MOBILE_REV = "51804a6873ae1029257cf652179c960cceeecc75"
CHECKPOINT = "evaluate/checkpoints/FEAR-XS-NoEmbs.ckpt"
GRAPHS = ("fear_template", "fear_search", "visdrone")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(source, target, expected):
    if target.is_file() and digest(target) == expected:
        return
    if digest(source) != expected:
        raise ValueError(f"Checksum mismatch: {source}")
    temporary = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def checkout(source, target, revision):
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            clone = Path(directory) / "repo"
            subprocess.run(["git", "clone", str(source), str(clone)], check=True)
            subprocess.run(["git", "-C", str(clone), "checkout", "--detach", revision], check=True)
            clone.rename(target)
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"{target} is at {head}, expected {revision}")


def fetch(args):
    sources = MODELS / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((MODELS / "manifest.json").read_text())
    for path in (args.visdrone_onnx, args.visdrone_pt):
        name = "visdrone" + path.suffix
        stage(path, sources / name, manifest["visdrone"][name])
    if args.detector_only:
        return
    revision = args.fear_revision
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("--fear-revision must be a full FEARTracker commit SHA")
    checkout(args.fear_repo, sources / "FEARTracker", revision)
    checkout(args.mobile_repo, sources / "mobile-vision", MOBILE_REV)
    checksum = digest(sources / "FEARTracker" / CHECKPOINT)
    provenance = sources / "fear-source.json"
    metadata = {"revision": revision, "checkpoint_sha256": checksum, "mobile_revision": MOBILE_REV}
    if provenance.exists() and json.loads(provenance.read_text()) != metadata:
        raise ValueError("FEAR source provenance changed")
    provenance.write_text(json.dumps(metadata, indent=2) + "\n")


def load_fear():
    import collections
    import collections.abc

    # The pinned mobile-vision source predates Python 3.10.
    for name in ("Mapping", "MutableMapping", "Sequence", "Iterable"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    import torch
    import yaml

    sources = MODELS / "sources"
    repo = sources / "FEARTracker"
    sys.path[:0] = [str(repo), str(sources / "mobile-vision")]
    from model_training.model.fear_net import FEARNet

    config = yaml.safe_load((repo / "model_training/config/model/fear.yaml").read_text())
    config.pop("_target_")
    config["pretrained"] = False
    model = FEARNet(**config).eval()
    checkpoint = torch.load(repo / CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()
         if key.startswith("model.")},
        strict=True,
    )

    return model, repo


def export_fear(directory):
    import torch
    import yaml

    model, repo = load_fear()

    class Template(torch.nn.Module):
        def forward(self, image):
            return self.model.get_features(image)

    class Search(torch.nn.Module):
        def forward(self, image, features):
            result = self.model.track(image, features)
            return result["TARGET_REGRESSION_LABEL_KEY"], result["TARGET_CLASSIFICATION_KEY"]

    template, search = Template(), Search()
    template.model = search.model = model
    template.eval()
    search.eval()
    generator = torch.Generator().manual_seed(0)
    tracker = yaml.safe_load((repo / "model_training/config/tracker/siam_tracker.yaml").read_text())
    template_size = tracker["template_size"]
    search_size = tracker["instance_size"]
    template_image = torch.rand((1, 3, template_size, template_size), generator=generator)
    search_image = torch.rand((1, 3, search_size, search_size), generator=generator)
    export_checked(template, (template_image,), directory / "fear_template.onnx",
                   ["image"], ["template_features"])
    with torch.inference_mode():
        features = template(template_image)
    export_checked(search, (search_image, features), directory / "fear_search.onnx",
                   ["image", "template_features"], ["bbox", "cls"])


def export_checked(model, inputs, target, input_names, output_names):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    temporary = target.with_suffix(".partial.onnx")
    with torch.inference_mode():
        expected = model(*inputs)
        torch.onnx.export(model, inputs, str(temporary), opset_version=12,
                          input_names=input_names, output_names=output_names)
    onnx.checker.check_model(str(temporary))
    session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
    actual = session.run(None, dict(zip(input_names, (item.numpy() for item in inputs), strict=True)))
    expected = expected if isinstance(expected, tuple) else (expected,)
    for output, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(output, reference.numpy(), rtol=1e-3, atol=1e-4)
    temporary.replace(target)


def export_onnx(args):
    directory = MODELS / "onnx"
    directory.mkdir(parents=True, exist_ok=True)
    sources = MODELS / "sources"
    manifest = json.loads((MODELS / "manifest.json").read_text())
    stage(sources / "visdrone.onnx", directory / "visdrone.onnx",
          manifest["visdrone"]["visdrone.onnx"])
    if args.reexport_visdrone:
        import numpy as np
        import onnxruntime as ort
        from ultralytics import YOLO

        # Ultralytics writes beside the weights, away from the staged reference.
        exported = YOLO(str(sources / "visdrone.pt")).export(
            format="onnx", imgsz=(384, 640), batch=1, dynamic=False,
            nms=False, simplify=False, opset=12, device="cpu",
        )
        reference, actual = [
            ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for path in (directory / "visdrone.onnx", exported)
        ]
        image = np.random.default_rng(0).random((1, 3, 384, 640), dtype=np.float32)
        outputs = [session.run(None, {session.get_inputs()[0].name: image})[0]
                   for session in (reference, actual)]
        if any(output.shape != (1, 14, 5040) for output in outputs):
            raise ValueError("Unexpected VisDrone output shape")
        np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-3, atol=1e-3)
        shutil.copyfile(exported, directory / "visdrone-reexport.onnx")
    if not args.detector_only:
        export_fear(directory)


def checked(status, graph, operation):
    if status != 0:
        raise RuntimeError(f"{graph}: {operation} failed with status {status}")


def convert_or_verify(args):
    import numpy as np
    import onnx
    import onnxruntime as ort

    graphs = ("visdrone",) if args.detector_only else GRAPHS
    output = MODELS / "rknn"
    if args.command == "convert-rknn":
        output.mkdir(parents=True, exist_ok=True)
    reference_features = simulator_features = None
    generator = np.random.default_rng(0)
    with ExitStack() as stack:
        for graph in graphs:
            path = MODELS / "onnx" / f"{graph}.onnx"
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inputs = session.get_inputs()
            if graph == "visdrone" and inputs[0].shape != [1, 3, 384, 640]:
                raise ValueError("Unexpected VisDrone input shape")
            image = generator.random(inputs[0].shape, dtype=np.float32)
            reference_inputs = [image]
            simulator_inputs = [image]
            if graph == "fear_search":
                reference_inputs.append(reference_features)
                simulator_inputs.append(simulator_features)
            expected = session.run(None, dict(zip(
                (item.name for item in inputs), reference_inputs, strict=True)))
            if graph == "visdrone" and expected[0].shape != (1, 14, 5040):
                raise ValueError("Unexpected VisDrone output shape")
            if args.onnx_only:
                reference_features = expected[0]
                if any(not np.isfinite(item).all() for item in expected):
                    raise ValueError(f"{graph}: nonfinite ONNX output")
                print(f"{graph}: ONNX verified")
                continue

            from fear_edge_tracker.models import build_rk3588_fp16

            model = build_rk3588_fp16(path)
            stack.callback(model.release)
            if args.command == "convert-rknn":
                checked(model.export_rknn(str(output / f"{graph}.rknn")), graph, "export")
            checked(model.init_runtime(), graph, "initialize simulator")
            actual = model.inference(inputs=simulator_inputs,
                                     data_format=["nchw"] * len(simulator_inputs))
            if actual is None:
                raise RuntimeError(f"{graph}: no simulator output")
            for candidate, reference in zip(actual, expected, strict=True):
                if candidate.shape != reference.shape or not np.isfinite(candidate).all():
                    raise ValueError(f"{graph}: invalid simulator output")
                print(f"{graph}: {candidate.shape}, max abs error "
                      f"{np.max(np.abs(candidate - reference)):.6g}")
            reference_features, simulator_features = expected[0], actual[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    acquire = commands.add_parser("fetch")
    acquire.add_argument("--fear-revision", default="")
    acquire.add_argument("--fear-repo", default=FEAR_URL)
    acquire.add_argument("--mobile-repo", default=MOBILE_URL)
    local = ROOT.parent / "rk_emu_demo" / "artifacts" / "visdrone"
    acquire.add_argument("--visdrone-onnx", type=Path, default=local / "visdrone.onnx")
    acquire.add_argument("--visdrone-pt", type=Path, default=local / "source/models/visdrone.pt")
    export = commands.add_parser("export-onnx")
    export.add_argument("--reexport-visdrone", action="store_true")
    convert = commands.add_parser("convert-rknn")
    int8 = commands.add_parser("convert-fear-int8")
    int8.add_argument("--video", type=Path, required=True)
    int8.add_argument("--log", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--onnx-only", action="store_true")
    convert.set_defaults(onnx_only=False)
    for command in (acquire, export, convert, verify):
        command.add_argument("--detector-only", action="store_true")
    handlers = {"fetch": fetch, "export-onnx": export_onnx,
                "convert-rknn": convert_or_verify, "verify": convert_or_verify}
    args = parser.parse_args()
    try:
        if args.command == "convert-fear-int8":
            from fear_int8 import convert_fear_int8

            convert_fear_int8(args, MODELS, digest)
        else:
            handlers[args.command](args)
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()
