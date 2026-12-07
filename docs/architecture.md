# FEAR Edge Tracker architecture

FEAR Edge Tracker is a Python library for tracking one selected object in video. It returns a Kalman prediction for every submitted frame. FEAR-XS supplies visual measurements while tracking, and VisDrone YOLO searches for the target after loss. The library uses CPU ONNX Runtime for workstation use and supports RKNN Toolkit Lite2 for RK3588 deployment.

[Main component diagram with code links](main-components.md)

## Image capture to bounding box

```mermaid
flowchart LR
    A["Capture image"] --> B["Submit frame and timestamp"]
    B --> C["Predict target position"]
    C --> D["Publish bounding-box result"]
    B --> E["Run visual inference in background"]
    E --> F["Correct target estimate"]
    F -.->|Updates future predictions| C
```

## Replay pipeline drill-down

```mermaid
flowchart LR
    Frame["Retained replay frame"]

    subgraph Camera["Camera stabilization"]
        Pose["Estimate camera pose from background features"]
    end

    Frame --> Pose
    Pose -->|"Frame with attached pose"| Predict["Kalman predicts in image coordinates"]
    Predict --> Publish["Publish bounding box"]

    Pose --> Pending["Latest pending inference frame"]
    Pending --> Plan{"Tracking or detector turn?"}

    subgraph Fear["FEAR tracking"]
        Search["Search around the predicted box"]
        Score["Return box and confidence"]
        Search --> Score
    end

    subgraph Yolo["YOLO recovery"]
        Crops["Search candidate crops"]
        Match["Select a detection or report no match"]
        Crops --> Match
    end

    Plan -->|"Track or confirm"| Search
    Plan -->|"Lost and detector turn"| Crops
    Score --> Commit["Validate measurement and update tracker state"]
    Match --> Commit
    Commit -.->|"Accepted measurement updates future predictions"| Predict
    Commit -.->|"Choose the next inference turn"| Plan
```

Replay estimates the camera pose before submitting each retained frame. The library also supports a background camera worker for other callers. Kalman projects the stabilized estimate into image coordinates and publishes a result for each submitted frame while inference runs separately.

A selected YOLO detection corrects Kalman and can replace the FEAR search template. FEAR gets the next turn even when YOLO finds no match. Two successive valid FEAR confirmations restore tracking.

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

## Tracking and recovery data flow

The [frame inbox](../src/fear_edge_tracker/pipeline.py) protects a waiting seed and keeps the newest ordinary frame. The application uses one job planner for dispatch and debug previews. A preview projects to the next retained timestamp using the latest completed camera pose. Dispatch uses the pose attached to the actual frame and consumes any one-shot recovery anchor.

The replay example applies the frame stride before submission. Each retained frame keeps its source ID and timestamp and produces a result immediately. The inference worker takes the newest pending frame when it is ready.

```mermaid
flowchart LR
    VIDEO["Camera or recorded video"] --> INGRESS["Frame ID and capture time"]
    SEED["Selected box and class"] --> INGRESS
    INGRESS -.-> SLOT["Latest frame for camera motion"]
    SLOT --> CAMERA["Optional background camera motion"]
    CAMERA --> POSE["Latest completed pose"]
    POSE -.->|"Attach without waiting"| INGRESS

    INGRESS --> PUBLISH["Predict and project at submitted frame time"]
    PUBLISH --> RESULT["TrackingResult"]
    INGRESS --> INBOX["Protected seed or latest pending frame"]
    INBOX --> JOB["Plan one inference job"]
    JOB -->|"Seed"| TEMPLATE["Initialize FEAR template"]
    JOB -->|"Track or confirm"| FEAR["FEAR-XS"]
    JOB -->|"YOLO recovery turn"| CROP["Directional recovery crop at frame K"]
    CROP --> YOLO["VisDrone YOLO"]
    YOLO --> MAP["Map detections to full-frame coordinates"]
    MAP --> GATES["Check class, size, and identity"]
    FEAR --> VALIDATE
    VALIDATE -->|"FEAR result"| CHECK{"FEAR decision"}
    CHECK -->|"Accepted"| STABILIZE["Validate result for the current selection and history window"]
    CHECK -->|"Rejected"| LOSS["Coast or enter recovery"]
    PUBLISH -.->|"Measurement expired"| LOSS
    LOSS -.->|"When lost, select recovery job"| JOB
    GATES -->|"Accepted detection"| VALIDATE
    GATES -.->|"No match, continue recovery"| JOB
    TEMPLATE --> VALIDATE
    VALIDATE -->|"Seed or YOLO"| STABILIZE["Map accepted box with inverse pose K"]
    STABILIZE --> STATE["Commit Kalman state at capture time K"]
    STATE --> PUBLISH
    STATE --> SEARCH["Predict and project for the next inference frame"]
    SEARCH --> JOB
```

The seed path initializes the filter. Once tracking starts, a low FEAR score, a jump with an appearance drop, repeated rejections, or measurement expiration can trigger recovery. YOLO guides the next FEAR search. Fresh FEAR confirmations return the output to `tracking`.

The [NanoTracker pipeline reference](https://github.com/robobe/nano_tracker/blob/main/docs/edge-video-tracking-pipeline-plan.md) uses the same publication, camera pose, inference, and correction paths. Its normal tracker decision includes a motion gate and an immediate low-IoU loss trigger. FEAR uses its confidence threshold and jump-with-appearance-drop check during normal tracking. Recovery can use a FEAR-derived anchor and applies replay stride scaling to the crop. The history window bounds delayed results, and the single worker commits them in order.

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

[The recovery worker](../src/fear_edge_tracker/worker.py) first tries a crop around the FEAR box that triggered a low-score loss, when it is still fresh. It estimates direction from consecutive overlapping FEAR boxes and uses that direction to allocate crop padding. The regular Kalman crop uses predicted position, velocity, and uncertainty. A clipped detection can trigger an expanded crop, and two consistent weak FEAR boxes can supply a fallback search hint. The configured crop cap applies before replay scaling. The final crop fits inside the frame.

YOLO candidates are checked for class, size, appearance, and ambiguity. An appearance-verified handoff re-anchors Kalman to the detected box with zero velocity. The confidence-only fallback requires motion consistency and applies a weighted correction. The public state stays `lost` until two fresh FEAR confirmations pass their confidence, appearance, and recovery overlap checks.

## Running and tuning

- **Replay Car1** and **Replay Car9** propose a YOLO target on the first frame. Press **Space** to confirm it and play at the source video rate divided by the replay stride. The latest-frame queue can skip inference on intermediate frames. Replay shows the latest FEAR box with its source frame and continues playing during recovery.
- **Debug Car1** starts from the first local annotation, processes one frame at a time, and pauses on loss. Press **N** to step or **Space** to resume. The view shows the raw FEAR box, Kalman estimate, YOLO search areas, candidate detections, and the motion-padding arrow.
- Edit [`parameters.py`](../src/fear_edge_tracker/parameters.py) before launch to tune confidence, recovery crops, Kalman noise, and camera compensation. The configuration comments identify values that must match the exported models.
- Use the [README](../README.md) for installation and [model preparation](../scripts/prepare_models.py). Car1 hardware replay has been verified on a Radxa RK3588 using the RKNN backend. Car1 annotations are available locally, but frame alignment beyond the initial seed must be verified before scoring identity or IoU.

[VS Code task definitions](../.vscode/tasks.json) · [Replay example](../examples/video_demo.py) · [Model manifest](../models/manifest.json)
