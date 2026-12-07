# From tracking loss to recovery

When FEAR loses the target, the tracker keeps publishing Kalman predictions while the inference worker searches with YOLO until it accepts a candidate. The status returns to `tracking` after two successive accepted FEAR confirmations.

```mermaid
flowchart TD
    A["Tracking enters lost"] --> B["YOLO searches eligible crops in order"]
    B --> C{"Candidate accepted?"}
    C -->|Yes| D["Correct Kalman or reset it and install a new search template"]
    C -->|No| E["Keep the existing estimate and template"]
    D --> F["FEAR checks the next eligible inference frame"]
    E --> B
    F --> G{"Fresh result passes confidence, appearance and overlap?"}
    G -->|No| B
    G -->|Yes| H{"Two successive confirmations?"}
    H -->|No| F
    H -->|Yes| I["Return to tracking"]
```

## Where YOLO runs

During recovery, YOLO runs in the **same long-lived inference subprocess as
FEAR**. The worker loads both models at startup. When the tracker enters
`lost`, it schedules a YOLO job in the existing process. A miss schedules
another YOLO job on the next eligible frame, and an accepted detection hands
the next job back to FEAR for confirmation. The models stay loaded throughout
recovery and are released when the worker shuts down.

If normal replay starts without a seed, its initial YOLO search runs in the
replay process before it starts the inference worker.

[Worker lifecycle](../src/fear_edge_tracker/worker.py) · [Initial YOLO search](../examples/video_demo.py)

## How the worker searches

- **Loss.** A low FEAR score, a jump with an appearance drop, repeated rejected measurements, or an expired measurement can enter `lost`. The next eligible inference frame gets a detector turn. Normal replay can replace pending frames, so inference frame IDs can skip.
- **Search order.** A fresh low-score FEAR box gives YOLO a provisional location to try first. The primary crop comes from the Kalman prediction, velocity, and uncertainty. A suitably clipped candidate can trigger an expanded retry. A fresh hint from consistent weak FEAR observations can supply a fallback. Jump recovery instead starts at the last accepted FEAR location and requires appearance verification.
- **Candidate selection.** The worker maps detections back to full-frame coordinates, checks class, clipping and size, and compares appearance to the trusted FEAR template. Motion can break a close appearance tie in eligible crops. An appearance-verified handoff re-anchors Kalman with zero velocity and installs a new search template. In an eligible crop with no appearance-verified candidate, one sufficiently confident, motion-consistent detection can correct Kalman while retaining the existing template.
- **Confirmation.** YOLO hands the next turn to FEAR after an accepted candidate. On `no_match`, the next eligible inference frame runs YOLO again. FEAR must produce a valid box with enough confidence, sufficient appearance similarity, and sufficient overlap with the prediction. Its measurement must still be fresh. The first accepted confirmation corrects Kalman while status stays `lost`. The second restores `tracking`.

[Crop and candidate selection](../src/fear_edge_tracker/worker.py) · [Job planning and confirmation](../src/fear_edge_tracker/edge.py) · [Thresholds and defaults](../src/fear_edge_tracker/parameters.py)

## Historical Car1 frame sequence

These images use the Debug Car1 annotation seed, CPU ONNX, camera compensation, and the existing debug overlay. The numbers are source frame IDs. This recording predates the YOLO retry rule. Under the current rule, frame 511’s `no_match` is followed by another YOLO search.

### Frame 510 · FEAR loses the target

The low-confidence FEAR result triggers loss. The dashed magenta boxes preview the eligible YOLO crops for the next step.

![Frame 510 with low-confidence FEAR tracking and dashed YOLO previews](images/tracking-recovery/car1-510.jpg)

### Frame 511 · YOLO tries two crops

The solid magenta outlines show the crops actually searched. YOLO tries `fear low score` first, then the Kalman `primary` crop, and returns `no_match`. Gray boxes mark rejected candidates.

![Frame 511 with the FEAR low-score and primary YOLO crops](images/tracking-recovery/car1-511.jpg)

### Frame 512 · FEAR passes the first confirmation

The decision is `confirmation_pending`. The Kalman estimate incorporates the measurement while the public status remains `lost`.

![Frame 512 with the first FEAR confirmation and lost status](images/tracking-recovery/car1-512.jpg)

### Frame 513 · FEAR restores tracking

The second consecutive accepted confirmation changes the status to `tracking`.

![Frame 513 with tracking restored](images/tracking-recovery/car1-513.jpg)

## Inspect recovery in VS Code

Run **FEAR Edge Tracker: Debug Car1**, then press **Space** to run or **N** to advance one retained frame while paused. The task prints the JSONL path in its terminal. Find the `measurement_decision` records for the relevant frame IDs and compare the decision with `search_crops` and `candidates`. A selected YOLO handoff appears as `detector_correction` and uses the handoff color in the overlay. A publish-time loss can also be recorded as `debug_loss`.

[VS Code tasks](../.vscode/tasks.json) · [Overlay and replay controls](../examples/video_demo.py)
