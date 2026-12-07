# Car1 CPU ONNX inference report

Source log [car1.jsonl](../output/fear-edge-car1-replay.0mJJMTah/car1.jsonl)



The tracker publishes a prediction from its latest estimate for each submitted frame. Background inference uses FEAR to track the target and YOLO to search during recovery. An accepted measurement updates the estimate for future results.

## Inference timing

All **848 FEAR tracking jobs** completed within the **33.33 ms** frame interval at 30 FPS. All **24 pending-frame replacements** occurred while YOLO was running.

| Operation | Completed jobs | Fastest | Median | p95 | Slowest |
|---|---:|---:|---:|---:|---:|
| FEAR seed | 1 | 4.60 ms | 4.60 ms | — | 4.60 ms |
| FEAR tracking | 848 | 13.68 ms | 17.74 ms | 22.80 ms | 32.29 ms |
| YOLO recovery | 4 | 169.51 ms | 277.84 ms | — | 286.26 ms |

The slowest FEAR tracking job ran on frame **104**. YOLO timings are listed individually because the run had four recovery jobs.

| Source frame | YOLO job time | Crops searched | Decision | Pending frames replaced during job |
|---:|---:|---:|---|---:|
| 312 | 169.51 ms | 1 | Detector correction | 4 |
| 511 | 286.26 ms | 2 | No match | 7 |
| 734 | 274.96 ms | 2 | No match | 6 |
| 780 | 280.73 ms | 2 | No match | 7 |

## YOLO handoffs and FEAR confirmations

| YOLO frame | Handoff result | First FEAR confirmation | Tracking restored |
|---:|---|---:|---:|
| 312 | Class 3 selected from the low-score FEAR crop. YOLO confidence 0.904 and appearance similarity 0.904. | 317 | 318 |
| 511 | No handoff. Both crops returned no acceptable match. | 519 | 520 |
| 734 | No handoff. Both crops returned no acceptable match. | 741 | 742 |
| 780 | No handoff. Both crops returned no acceptable match. | 788 | 789 |

The selected detection at frame 312 had a full-frame box of `(778.34, 453.15, 41.74, 31.09)` pixels in `(x, y, width, height)` order. The tracker reset Kalman and installed the detection's FEAR search template. After each of the other three YOLO jobs, FEAR recovered using the existing estimate and template.

The demo published **877 frames** and completed **853 inference jobs**. Every recorded start had a corresponding finish. Timings come from the JSONL `inference_finished.duration_ms` field, matched to `inference_started` by job ID. They cover full worker jobs, including preprocessing, inference, and result handling.
