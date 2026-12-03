# FEAR Edge Tracker architecture

FEAR Edge Tracker is a Python library for tracking one selected object in video. It returns a Kalman prediction for every submitted frame. FEAR-XS supplies visual measurements while tracking, and VisDrone YOLO searches for the target after loss. The library uses CPU ONNX Runtime for workstation use and supports RKNN Toolkit Lite2 for RK3588 deployment.

## Library block diagram

```mermaid
flowchart LR
    APP["Camera or video app"]
    OUT["TrackingResult<br/>One per submitted frame"]
    LOG["Optional JSON Lines log"]

    subgraph HOST["Application process"]
        SUBMIT["EdgeTracker.submit<br/>Copy and timestamp frame"]
        QUEUE["Protected seed<br/>Latest pending frame"]
        FILTER["Kalman estimate<br/>Predict at capture time"]
        COMMIT["Validate and commit<br/>Track status and recovery"]
        CAMERA["Optional background<br/>camera compensation"]
    end

    subgraph INFERENCE["Spawned inference process"]
        ROUTE["One active job"]
        FEAR["FEAR-XS<br/>Template and search graphs"]
        YOLO["VisDrone YOLO<br/>Bounded recovery crops"]
        ADAPTER["Model adapter<br/>ONNX Runtime or RKNN Lite2"]
    end

    APP -->|"BGR frame, ID, capture time, optional seed"| SUBMIT
    SUBMIT -->|"Current capture time"| FILTER
    FILTER --> OUT
    SUBMIT --> QUEUE
    SUBMIT -.-> CAMERA
    CAMERA -.->|"Latest completed pose"| SUBMIT
    QUEUE --> ROUTE
    FILTER -->|"Predicted box, velocity and uncertainty"| ROUTE
    ROUTE -->|"Initialize, track or confirm"| FEAR
    ROUTE -->|"Search for a lost target"| YOLO
    FEAR --- ADAPTER
    YOLO --- ADAPTER
    FEAR -->|"FEAR box and score"| COMMIT
    YOLO -->|"Selected detection and search diagnostics"| COMMIT
    COMMIT -->|"Accepted measurement at its capture time"| FILTER
    COMMIT -.->|"Next operation"| ROUTE
    SUBMIT -.-> LOG
    COMMIT -.-> LOG
```

## Frame and measurement flow

1. The application submits a `uint8` BGR image with an increasing frame ID and capture timestamp in seconds. To select a target, include a `Detection` with the class ID and full-frame `(x, y, width, height)` box on the matching frame.
2. [`EdgeTracker`](../src/fear_edge_tracker/edge.py) copies the frame and immediately returns an immutable `TrackingResult` from the latest committed estimate. The result includes the frame and target IDs, status, estimated box, source measurement frame, measurement age, and center-position uncertainty.
3. The worker handles one frame at a time. New submissions can replace the single pending frame. A seed waiting for initialization is protected. A completed inference can update the filter at the measurement's capture time and influence later results. Previously returned results remain fixed. Obsolete selections and measurements outside the history window are discarded.
4. [The Kalman filter](../src/fear_edge_tracker/motion.py) tracks the box center, area, aspect ratio, center velocity, and area change rate. When camera compensation is enabled, it keeps the center in stabilized coordinates and projects it back into the frame using the attached pose.

## Tracking, loss, and recovery

| Status | Meaning |
| --- | --- |
| `acquiring` | The current selection is waiting for FEAR template initialization. |
| `tracking` | The tracker has a fresh accepted measurement and is following the target. |
| `coasting` | The filter is still predicting after a rejection below the loss limit. |
| `lost` | Recovery is active. Any returned box is a prediction until FEAR confirms recovery. |
| `stalled` | The inference worker stalled or failed. The application can request a replacement and submit a new seed once it is ready. |

Normal tracking accepts valid FEAR boxes that meet the confidence threshold. IoU with the prediction and motion distance are recorded for diagnostics. With the default low-score trigger enabled, a valid FEAR result below the threshold enters `lost` and schedules YOLO on the next eligible frame. Repeated invalid inference results or an expired measurement can also cause loss. A sudden jump combined with an appearance drop rejects the FEAR box before updating Kalman and starts an appearance-verified YOLO search from the last accepted FEAR box.

[The recovery worker](../src/fear_edge_tracker/worker.py) first tries a crop around the FEAR box that triggered a low-score loss, when it is still fresh. It estimates direction from consecutive overlapping FEAR boxes and uses that direction to allocate crop padding. The regular Kalman crop uses predicted position, velocity, and uncertainty. A clipped detection can trigger an expanded crop, and two consistent weak FEAR boxes can supply a fallback search hint. All crops are bounded by the frame dimensions and the configured cap.

YOLO candidates are checked for class, size, appearance, and ambiguity. An appearance-verified handoff re-anchors Kalman to the detected box with zero velocity. The confidence-only fallback requires motion consistency and applies a weighted correction. The public state stays `lost` until two fresh FEAR confirmations pass their confidence, appearance, and recovery overlap checks.

## Running and tuning

- **Replay Car1** and **Replay Car9** propose a YOLO target on the first frame. Press **Space** to confirm it and play at the source video cadence. The latest-frame queue can skip inference on intermediate frames. Replay shows the latest FEAR box with its source frame and continues playing during recovery.
- **Debug Car1** starts from the first local annotation, processes one frame at a time, and pauses on loss. Press **N** to step or **Space** to resume. The view shows the raw FEAR box, Kalman estimate, YOLO search areas, candidate detections, and the motion-padding arrow.
- Edit [`parameters.py`](../src/fear_edge_tracker/parameters.py) before launch to tune confidence, recovery crops, Kalman noise, and camera compensation. The configuration comments identify values that must match the exported models.
- Use the [README](../README.md) for installation and [model preparation](../scripts/prepare_models.py). The physical RK3588 deployment has yet to be verified in this project. Car1 annotations are available locally, but frame alignment beyond the initial seed must be verified before scoring identity or IoU.

[VS Code task definitions](../.vscode/tasks.json) · [Replay example](../examples/video_demo.py) · [Model manifest](../models/manifest.json)
