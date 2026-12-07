# FEAR Edge Tracker

A Python tracking library and model preparation tools for FEAR-XS tracking and VisDrone detection on RK3588.

## Overview

Track a selected object in a video stream with one prediction per submitted frame. Inference runs asynchronously, and VisDrone searches for the selected object when FEAR-XS loses it.

## Features

- Return immutable per-frame results using capture-time Kalman prediction.
- Recover with bounded VisDrone search. An appearance-verified handoff re-anchors the Kalman estimate to the detection and resets its velocity. YOLO keeps searching until it accepts a candidate. Two fresh FEAR confirmations with sufficient overlap are then required to resume tracking. The minimum YOLO crop is four times the reference box dimensions, subject to the frame cap and clipping. A substantially undersized candidate touching a crop edge can trigger a retry with a five-times minimum. Two consistent, low-confidence FEAR boxes can guide a wider YOLO fallback crop during recovery. They provide search evidence while the Kalman estimate continues from its last accepted measurement.
- Replay recorded video with stepped inference, overlays, JSON Lines logs, and optional camera compensation.
- Stage and checksum the existing VisDrone ONNX graph and PyTorch checkpoint.
- Export FEAR-XS template and search graphs and compare the ONNX outputs with PyTorch.
- Build RK3588 artifacts and compare simulator outputs with ONNX Runtime.

## Architecture

```text
FEAR checkpoint → template ONNX + search ONNX → RKNN build → simulator
VisDrone weights → reference or regenerated ONNX → RKNN build → simulator
```

The capture process publishes estimates and schedules the newest pending frame. A spawned inference process owns all model sessions. The FEAR search graph takes the template graph's features as its second input.

## Requirements

Use Linux, CPython 3.12, uv, and Git. Interactive replay requires a desktop display. RKNN conversion requires the x86-64 Toolkit2 wheel. Deploying the RKNN backend requires a compatible ARM64 Toolkit Lite2 wheel and RK3588 NPU runtime.

## Installation

From the project root, install CPU inference and the replay dependencies in a runtime environment.

```sh
uv sync --extra onnx --group demo
```

Use a separate environment for model preparation. Upstream model tooling installs a headless OpenCV build that shares the `cv2` namespace with the GUI build.

```sh
uv python install 3.12
export UV_PROJECT_ENVIRONMENT=.venv-models
uv sync --group models
mkdir -p vendor
wheel=rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
curl --fail --location --output "vendor/$wheel" "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/rknn-toolkit2/packages/x86_64/$wheel"
uv pip install "vendor/$wheel"
```

Use `uv run --no-sync` after installing the wheel. An exact environment sync can remove the separately installed vendor package. Unset `UV_PROJECT_ENVIRONMENT` before running the demo.

## Quick Start

With the local VisDrone assets staged, validate the detector graph from the model preparation environment.

```sh
uv run --no-sync python scripts/prepare_models.py export-onnx --detector-only
uv run --no-sync python scripts/prepare_models.py verify --detector-only --onnx-only
```

Successful inference prints `visdrone: ONNX verified`.

## Usage

Use the verified upstream revision for model preparation. The checkpoint is bundled in that repository. The fetch command below uses the staged detector assets included in this workspace.

```sh
fear_revision=0a3bd039918909c79c1b7e55a4bfb7807520abde
uv run --no-sync python scripts/prepare_models.py fetch --fear-revision "$fear_revision" \
  --visdrone-onnx models/sources/visdrone.onnx --visdrone-pt models/sources/visdrone.pt
uv run --no-sync python scripts/prepare_models.py export-onnx
uv run --no-sync python scripts/prepare_models.py convert-rknn
uv run --no-sync python scripts/prepare_models.py verify
```

Use `--reexport-visdrone` with `export-onnx` to generate and compare `visdrone-reexport.onnx`. The staged reference graph is the default conversion input. VisDrone expects RGB float32 NCHW input `[1, 3, 384, 640]` normalized to 0–1 and returns `[1, 14, 5040]` before NMS. FEAR template and search use 128 × 128 and 256 × 256 crops, respectively. The template output feeds the search graph with the search crop.

### Interactive replay

From the runtime environment, launch the demo. YOLO searches until it finds the selected class, then starts tracking the highest-confidence match on that frame. Pass a seed to start from a known box, or press **R** while paused to select a different target. Replay draws the latest FEAR box in orange with its source frame when its score meets the tracking threshold. The Kalman estimate is red. Playback continues during loss and YOLO recovery.

```sh
uv run --no-sync python examples/video_demo.py data/car1.mp4 --class-id 3 --log car1.jsonl
```

The replay demo configures console logging through `LOGGING_CONFIG` in
[`examples/video_demo.py`](examples/video_demo.py). The default filter shows
demo and tracker messages at INFO, including the library version and worker
readiness after target selection. Set the `fear_edge_tracker` filter to
WARNING for quieter output or DEBUG for recovery decisions. Applications embedding the library
can configure their own Loguru handlers. The `--log` option controls the
separate JSONL event file. The VS Code **Replay Car1** task writes JSONL automatically and prints the
path to its new run directory under `output/`. The Radxa task writes under `output/` in the
remote checkout.

Press **Space** to pause or resume, **N** to step, **R** to reselect while paused, and **Q** to quit. Pass `--seed` with a JSON file such as `{"frame_id": 0, "box": [623, 476, 69, 89], "class_id": 3}` for reproducible selection. When camera compensation is enabled, normal and debug replay fit the pose before submitting each retained frame. A successful fit is attached to that same frame. A failed fit holds the last accepted pose. Normal replay paces submissions against the source rate and keeps every retained frame when processing overruns. On an RK3588 deployment with prepared models and Toolkit Lite2, select `--engine rknn`.

### Debug and diagnostics

Normal library tracking keeps compact decision fields and avoids detailed
candidate and publication records. Pass `diagnostics=True` to `EdgeTracker`
to inspect detailed decisions without writing a file. Replay with `--log`
enables detailed records and candidate overlays. Frame-exact replay with
`--debug` uses a separate debug session and still supports pause-on-loss and
recovery previews. Existing `EdgeLog`, `submit(debug=True)`, and
`debug_snapshot()` imports and calls continue to work.

### FEAR stage timing

Set `FEAR_TRACK_TIMING = True` in `src/fear_edge_tracker/parameters.py` and
start replay with `--log` and a new output path. Each completed FEAR track
record has a `fear_timing` object in the `measurement_decision` event. It
contains the engine name and integer durations in nanoseconds
(`preprocess_ns`, `inference_ns`, `runtime_call_ns`, `postprocess_ns`, and
`track_total_ns`).
Inference includes runtime input binding and finite-output validation.
`track_total_ns` covers the search from crop to decoded box.
`template_refresh_ns` measures the subsequent template crop and inference
and is JSON null when the worker skips the refresh. Join the
`measurement_decision` and `inference_finished` records on `run_id` and
`job_id` to compare both stages with whole-job `duration_ms`. That interval
also includes work between the stages and return of the worker result.

### Headless FEAR benchmark

Run this on each machine with the same video and seed JSON. For the Car1
example, save `{"frame_id": 0, "box": [623, 476, 69, 89], "class_id": 3}`
as `car1-seed.json`.

```sh
uv run --no-sync python scripts/benchmark_fear.py data/car1.mp4 car1-seed.json \
  onnx models/onnx workstation-cpu car1-onnx.jsonl
```

On the board, use `rknn models/rknn` and a board-specific hardware label and
output name. For host simulation, use `rknn-sim models/onnx` in the Toolkit2
environment. The output path must be new. Each run records the hardware label,
runtime version, model hashes, and video hash. Startup, template generation,
and the first search are recorded separately. By default the benchmark then
discards 10 warm-up searches and measures up to 300 warm searches.

Before comparing summary median and p95, match the video SHA-256, seed box, and
frame indices in the `search` records. Check model hashes to identify which
artifacts were compared. `runtime_call_ns` measures the host-observed runtime
call. `inference_ns` also includes input binding and output validation. The
benchmark uses the same search box on every frame and records the predicted
box and score. Use annotated ground truth and a full tracker run to evaluate
end-to-end tracking accuracy.

### Radxa FEAR first 200 frames

On the Radxa, run the fixed Car1 search benchmark from the project directory.

```sh
.venv/bin/python scripts/benchmark_fear_radxa.py
```

The command prints one summary and creates no log file. It reports preprocessing,
inference, postprocessing, and total time for cold frame 0, followed by medians
and ground-truth IoU for frames 1–199. Frame 0 supplies the template and search
box. The search box stays fixed throughout the run.

To measure synchronous camera stabilization with the same video and FEAR models,
run the stabilized variant.

```sh
.venv/bin/python scripts/benchmark_fear_radxa_stabilized.py
```

The stabilization checkpoint covers camera pose fitting and projection of the
search box into the current frame. FEAR reads the original image and the
ground-truth comparison uses current-frame coordinates. Total time includes
stabilization, preprocessing, inference, and postprocessing.

To guide each FEAR search with Kalman prediction, run the third variant.
Use the same thread limits when comparing all three commands on the Radxa.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/benchmark_fear_radxa_kalman.py
```

Kalman predicts in stabilized coordinates and corrects from FEAR boxes that
meet the tracking confidence threshold. Its timing row includes prediction,
projection, and correction. Ground-truth IoU still uses the raw FEAR box for
each frame so it can be compared with the other variants.

### Frame-exact debugging

Run **FEAR Edge Tracker: Debug Car1** from VS Code's **Tasks: Run Task** menu, or launch the example directly.

```sh
uv run --no-sync python examples/video_demo.py data/car1.mp4 --class-id 3 --debug \
  --seed data/anno/UAV123_10fps/car1_1.txt
```

Debug Car1 opens fullscreen and starts paused with the first annotated box already selected. Press **Space** to play. For a different recording, supply a matching seed or omit it to draw a box. Debug mode waits for each frame's inference and pauses on the frame that first enters `lost`. Press **N** to step one retained frame or **Space** to resume until the next loss episode. The overlay shows source video FPS, measured output FPS, and Kalman FPS. Kalman FPS counts only published results with an estimate for the active selection. The output rate uses wall-clock time between recent published results, including time spent waiting or paused between submissions. Each returned YOLO detection shows its class ID, confidence, and decision on the searched frame. The terminal reports the failure reason and available gate measurements.

| Box color | Meaning |
| --- | --- |
| Orange | Raw FEAR tracker box |
| Red | Committed Kalman estimate and the last 60 debug frame centers |
| Dashed magenta | Preview of the next YOLO search area on the paused frame |
| Solid magenta | Actual YOLO crop on the frame searched |
| Gray | Rejected YOLO detection |
| Cyan | YOLO detection selected for handoff to FEAR |
| Yellow arrow | Direction and forward padding used to place and size the YOLO crop |

### RK3588 FP16 simulator replay

Run **FEAR Edge Tracker: Debug Car1 RKNN Simulator** from VS Code's **Tasks: Run Task** menu. The task uses the Toolkit2 simulator from `.venv-models`, starts paused on the annotated Car1 target, and prints its JSON Lines log path. It compiles the RK3588 FP16 graphs from `models/onnx` when the worker starts.

For source-paced playback, run **FEAR Edge Tracker: Replay Car1 RKNN Simulator**. YOLO locates the target and playback starts automatically. Replay keeps submitting at the video cadence while simulator inference catches up and prints a separate replay log path.

Prepare the simulator environment after downloading the Toolkit2 wheel under [Installation](#installation).

```sh
UV_PROJECT_ENVIRONMENT=.venv-models uv sync --group models --group demo --extra onnx
uv pip install --python .venv-models/bin/python --no-deps vendor/rknn_toolkit2-2.3.2-cp312-*.whl
uv pip install --python .venv-models/bin/python --no-deps --reinstall opencv-python==4.11.0.86
.venv-models/bin/python scripts/prepare_models.py convert-rknn
```

`convert-rknn` exports the FEAR template, FEAR search, and VisDrone models to `models/rknn` and compares simulator tensors with ONNX Runtime. The build uses FP16 with integer quantization disabled. The exported files are for the board backend selected by `--engine rknn`.

To build an experimental W8A8 FEAR pair, first run CPU ONNX Replay Car1 with
JSONL enabled. Pass the resulting log and its matching video to Toolkit2:

```sh
.venv-models/bin/python scripts/prepare_models.py convert-fear-int8 \
  --video data/car1.mp4 --log output/fear-edge-car1-replay.RUN_ID/car1.jsonl
```

Use the actual run directory in place of `RUN_ID`. The command exports the
FEAR pair, compiler logs, and `comparison.json` under `models/rknn-int8/`.
It compares the pair against FP16 in the local simulator. Simulator timings
measure the workstation. The board backend still uses `models/rknn/`.

### Radxa hardware replay

From a local VS Code window with an X display, run **FEAR Edge Tracker: Replay Car1 on Radxa** from **Tasks: Run Task**. The task uses passwordless SSH with X11 forwarding to `radxa@10.0.0.58` and expects the project, Python environment, and RKNN models under `~/projects/fear_edge_tracker` on the board. The task sets `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python on the board. The forwarded replay starts automatically after YOLO locates the target. Each run prints its remote log path.

### Python API

See the [library usage guide](docs/library-usage.md) for a complete frame loop and model loading examples.

Construct a context-managed `EdgeTracker(ModelFactory(Path("models/onnx")))` from a spawn-safe Python entry point. Submit increasing frame IDs and capture timestamps in seconds with `submit(frame_id, capture_time, frame, seed=...)`. Frames are uint8 BGR arrays. Supply `Detection((x, y, width, height), class_id)` on the matching seed frame. Each result reports the estimate, status, source measurement frame and age, position uncertainty, and measured `output_fps` and `kalman_fps` once enough results have been published. If the worker stalls, inspect `last_error`, call `restart_worker()`, then wait for readiness before submitting a fresh seed.

`TrackingResult.status` is a public `Status` enum. Compare it with
`Status.TRACKING`, `Status.COASTING`, or another member. The enum uses
lowercase values such as `tracking` for display and JSONL.

## Configuration

Edit [`fear_edge_tracker/parameters.py`](src/fear_edge_tracker/parameters.py) before launching replay or starting an inference worker. It contains the tracking thresholds, recovery gates and crop settings, Kalman noise, camera compensation, inference defaults, and diagnostic buffer settings. Model dimensions and normalization in the same module must match the exported artifacts. Explicit `EdgeTracker` constructor arguments still override their corresponding defaults.

`REPLAY_FRAME_STRIDE` accepts `1`, `2`, `3`, or `4` in normal and debug replay. The example submits one source frame per stride and keeps its original ID and timestamp. For a 30 FPS source such as Car1, the corresponding input rates are 30, 15, 10, and 7.5 Hz. Each debug step advances by one retained frame. The stride also multiplies the width and height of YOLO recovery crops, up to the frame dimensions.

The Kalman center defaults use measurement variance of 4 px² per axis and process acceleration variance of 6400 per axis. These settings let accepted FEAR boxes pull the estimate toward a turn faster.

Normal FEAR tracking uses confidence and measurement freshness. Tracker–prediction IoU and motion distance are available in diagnostics. FEAR recovery confirmations still use an overlap threshold, and YOLO's confidence-only handoff still requires motion consistency.

A sudden FEAR box jump combined with a drop in appearance similarity triggers recovery from the last accepted FEAR box. The trusted template stays frozen until recovery is confirmed. Tune the jump distance and appearance drop in the library parameters.

With `LOW_FEAR_SCORE_TRIGGERS_YOLO = True`, one valid FEAR box scored below `TRACKER_SCORE` triggers loss and schedules YOLO on the next eligible frame. The first crop uses that FEAR box and the center velocity measured from two recent overlapping FEAR boxes. If velocity is unavailable, the FEAR crop uses symmetric padding. The regular Kalman crop can run if the FEAR crop misses. Set this parameter to `False` to wait for the usual rejection count.

During YOLO recovery, a candidate that fails the motion check must retain at least 60% of the trusted width and height. In a close appearance tie during regular recovery, the sole motion-consistent contender can win if its YOLO confidence is at least 0.70. Recovery after an identity jump still requires an unambiguous appearance match.

- `--fear-repo` and `--mobile-repo` accept local Git clones for offline staging.
- `--visdrone-onnx` and `--visdrone-pt` override paths under the neighboring `rk_emu_demo/artifacts/visdrone/` directory. Copies must match the hashes in the model manifest.
- `--detector-only` limits a command to VisDrone. `verify --onnx-only` skips the simulator.

## Project Structure

```text
.agents/skills/maintain-readme/   README maintenance skill and template
src/fear_edge_tracker/          Importable library package
scripts/prepare_models.py       Model staging, export, and validation
examples/video_demo.py          Interactive OpenCV replay
models/                         Source manifest and local artifacts
```

## Development

Run `uv run --no-sync python examples/video_demo.py --help` to inspect replay options.

## Testing

Run `uv run --no-sync python -m unittest discover -s tests -v` for deterministic worker, recovery, freshness, and restart checks. FEAR template, FEAR search, and VisDrone passed ONNX Runtime graph checks and built in the RK3588 Toolkit2 simulator under Python 3.12. Host replay returned all submitted frames with p99 submission below 2 ms in the recorded 30 Hz runs. Deployment on physical RK3588 remains unverified.

Run `verify --onnx-only` to validate model graphs and check finite inference output. Run `verify` to rebuild and exercise the simulator and print maximum absolute output differences. FEAR export also compares each graph with PyTorch before publishing the ONNX file.

## Documentation

- [Project overview and library block diagram](docs/architecture.md)
- [Implementation plan](plans/edge-tracker-library-plan.md)
- [Model manifest](models/manifest.json)
- [README template](.agents/skills/maintain-readme/references/readme-template.md)
- [FEARTracker upstream](https://github.com/PinataFarms/FEARTracker)
- [Toolkit2 wheels](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknn-toolkit2/packages/x86_64)

## Troubleshooting

For a wheel compatibility error, check that the environment uses CPython 3.12 on x86-64. For a missing model, verify the input paths or supply a local Git clone at the pinned revision. For simulator build errors, check the graph and operation reported by the script and retain the Toolkit2 build log.

## Roadmap

- Validate the exported models on physical RK3588 hardware.

## Contributing

Contribution process is unspecified.

## License

Project license is unspecified. Upstream components retain their respective terms.
