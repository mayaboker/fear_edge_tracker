# FEAR Edge Tracker main components

Click a box to open its implementation. If your Markdown viewer blocks diagram links, use the code links below. [Mermaid link behavior](https://mermaid.js.org/syntax/flowchart.html#interaction)

```mermaid
flowchart LR
    V["Video replay"]
    P["Camera pose preparation"]
    T["Tracker core"]
    K["Kalman filter"]
    R["Tracking result"]
    W["Inference worker"]
    F["FEAR template and search"]
    Y["VisDrone YOLO"]
    M["Model factory"]
    O["ONNX Runtime adapter"]
    N["RKNN Lite adapter"]

    V -->|"Frame and capture time"| P
    P -->|"Frame with its pose"| T
    T -->|"Predict for this frame"| K
    K -->|"Current box and status"| R
    T -->|"Seed, track, or detect job"| W
    W -->|"Seed or track"| F
    W -->|"Recover a lost target"| Y
    F --> M
    Y --> M
    M --> O
    M --> N
    W -->|"Inference result"| T
    T -->|"Accepted measurement"| K

    click V href "../examples/video_demo.py" "Open video replay"
    click P href "../src/fear_edge_tracker/replay_camera.py" "Open frame-aligned camera pose preparation"
    click T href "../src/fear_edge_tracker/edge.py" "Open the tracker core"
    click K href "../src/fear_edge_tracker/motion.py" "Open Kalman prediction and correction"
    click R href "../src/fear_edge_tracker/types.py" "Open TrackingResult"
    click W href "../src/fear_edge_tracker/worker.py" "Open the inference worker"
    click F href "../src/fear_edge_tracker/models.py#L65" "Open FEAR template and search"
    click Y href "../src/fear_edge_tracker/worker.py#L92" "Open YOLO recovery"
    click M href "../src/fear_edge_tracker/models.py#L16" "Open ModelFactory"
    click O href "../src/fear_edge_tracker/engines/onnx.py" "Open the ONNX Runtime adapter"
    click N href "../src/fear_edge_tracker/engines/rknn.py" "Open the RKNN Lite adapter"
```

## Code links

| Box | Implementation |
|---|---|
| Video replay | [Frame submission and playback](../examples/video_demo.py) |
| Camera pose preparation | [Frame-aligned pose fitting](../src/fear_edge_tracker/replay_camera.py) |
| Tracker core | [Publication, job scheduling, and result handling](../src/fear_edge_tracker/edge.py) |
| Kalman filter | [Prediction and correction](../src/fear_edge_tracker/motion.py) |
| Tracking result | [Result fields and status](../src/fear_edge_tracker/types.py) |
| Inference worker | [Job dispatch](../src/fear_edge_tracker/worker.py#L186) |
| FEAR template and search | [Template and search methods](../src/fear_edge_tracker/models.py#L65) |
| VisDrone YOLO | [Recovery crop search](../src/fear_edge_tracker/worker.py#L92) |
| Model factory | [Engine selection](../src/fear_edge_tracker/models.py#L16) |
| ONNX Runtime adapter | [CPU inference](../src/fear_edge_tracker/engines/onnx.py) |
| RKNN Lite adapter | [Radxa inference](../src/fear_edge_tracker/engines/rknn.py) |
