# Use FEAR Edge Tracker from Python

Create an `EdgeTracker` with a `ModelFactory`, wait for its inference worker, and submit one frame at a time. The tracker publishes a Kalman estimate on the calling thread while the worker runs FEAR search and YOLO recovery in the background.

## Choose the engine and model files

`ModelFactory(directory, engine)` tells the worker which adapter and model directory to use. By default it loads `fear_template`, `fear_search`, and `visdrone`. The template graph encodes the selected target, the search graph tracks it, and VisDrone supplies candidates during recovery.

| Engine | Directory | Files and runtime |
|---|---|---|
| `onnx` | `models/onnx` | Three `.onnx` files using ONNX Runtime on the CPU |
| `rknn` | `models/rknn` | Three `.rknn` files using RKNN Toolkit Lite2 on the Radxa |
| `rknn-sim` | `models/onnx` | Three `.onnx` files compiled for host simulation using RKNN Toolkit2 |

Pass the factory itself to `EdgeTracker`. The worker calls it after the subprocess starts, which keeps inference sessions in the process that uses them. Keep all three graphs available for a full tracking loop, including recovery. The optional `graphs=` argument is useful for direct model tools. For example, `ModelFactory(Path("models/rknn"), "rknn", graphs=("visdrone",))()` opens a detector-only instance. Call its `close()` when done.

## Find a target with YOLO

If your application has no seed box, open a detector-only instance and call
`find_target(frame, class_id)`. It returns a `Detection` for the
highest-confidence match or `None` if this frame has no match. Keep reading
frames until it finds a target, then pass that detection as `seed=` when you
submit the same frame. Keep its original frame ID and timestamp. Close the
detector-only instance after acquisition. The regular tracker uses its own
YOLO graph for recovery.

```python
detector = ModelFactory(Path("models/onnx"), "onnx", graphs=("visdrone",))()
try:
    seed = detector.find_target(frame, class_id=3)
finally:
    detector.close()

if seed is not None:
    result = tracker.submit(frame_id, capture_time, frame, seed=seed)
```

## Initialize and run the loop

Save the example as a Python file and run it from the project root using the environment for your chosen engine. The `__main__` guard is required because the inference worker uses multiprocessing spawn. This example uses the known Car1 seed. For another video or camera, supply a box and class that match the target on the first submitted frame.

```python
from math import isfinite
from pathlib import Path
from time import monotonic, sleep

import cv2

from fear_edge_tracker import Detection, EdgeTracker, Status, parameters
from fear_edge_tracker.models import ModelFactory


def run_video(video, factory, seed):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Could not open {video} with a valid frame rate")

        startup = (
            parameters.RKNN_SIM_STARTUP_SECONDS
            if factory.engine == "rknn-sim"
            else parameters.STALL_SECONDS
        )
        with EdgeTracker(factory, startup_seconds=startup, camera_compensation=True) as tracker:
            if not tracker.wait_ready():
                raise RuntimeError(tracker.last_error or "Inference worker failed to start")

            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Could not read the seed frame")
            tracker.submit(0, 0.0, frame, seed=seed)
            if not tracker.wait_idle(startup) or tracker.worker_stalled:
                raise RuntimeError(tracker.last_error or "Target initialization timed out")
            decision = tracker.last_decision
            if decision is None or decision["decision"] != "seeded":
                raise RuntimeError(tracker.last_error or "Could not initialize the target")

            replay_start = monotonic()
            frame_id = 1
            last_result = None
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                capture_time = frame_id / fps
                sleep(max(0.0, replay_start + capture_time - monotonic()))
                result = tracker.submit(frame_id, capture_time, frame)
                if result.status is Status.STALLED:
                    raise RuntimeError(tracker.last_error or "Inference worker stalled")

                # Use result.box, result.status, and result.measurement_age here.
                last_result = result
                frame_id += 1

            if last_result is not None:
                print(f"Frame {last_result.frame_id} · {last_result.status} · {last_result.box}")
    finally:
        capture.release()


if __name__ == "__main__":
    factory = ModelFactory(Path("models/onnx"), "onnx")
    seed = Detection((623, 476, 69, 89), class_id=3)
    run_video(Path("data/car1.mp4"), factory, seed)
```

On the Radxa, use `ModelFactory(Path("models/rknn"), "rknn")`. The VS Code Radxa task limits CPU numerical threads before Python starts. Use the same settings if you want to reproduce those performance conditions from a terminal.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python your_tracker.py
```

For live input, submit the next frame as it arrives and use its capture timestamp in seconds. Each frame must be a nonempty `uint8` NumPy array in BGR order with shape `(height, width, 3)`. Frame IDs and timestamps must strictly increase. Keep original source IDs and timestamps when skipping frames.

## Read results and handle recovery

- **`result.box`** gives the estimate in the submitted frame as `(x, y, width, height)` in pixels. It can be `None` while the tracker is acquiring a target. Once seeded, Kalman can keep publishing predictions between accepted measurements.
- **`measurement_frame` and `measurement_age`** identify the last accepted measurement and its age in seconds. A result can refer to a newer frame than the measurement because `submit()` returns immediately. The inbox keeps the newest pending frame, so the worker can skip inference on intermediate frames.
- **`result.status`** distinguishes `ACQUIRING`, `TRACKING`, `COASTING`, `LOST`, and `STALLED`. During `LOST`, use the status and measurement age to decide whether to display the prediction. YOLO retries until it hands off an accepted box, then FEAR confirms recovery.
- **Reseeding and worker restart.** Submit a new frame with `seed=Detection(...)` to select a target. After a stall, inspect `tracker.last_error`, call `tracker.restart_worker()`, and wait for readiness before sending a fresh seed on a newer frame. Exiting the tracker context closes the worker and camera-motion thread.

Set `camera_compensation=False` if your input does not need camera-motion fitting. If your application already computes frame poses, use `prepared_camera_pose=True` and pass `camera_pose=(matrix, pose_frame_id, pose_capture_time)` with each frame. The matrix maps stabilized coordinates into image coordinates. See the [camera compensation guide](camera-compensation.md) for the pose convention.

To inspect detailed decisions, pass `diagnostics=True` to `EdgeTracker`. To save JSONL telemetry, create an `EdgeLog` on a new path, pass it as `log=log`, and keep it open until after the tracker closes.
