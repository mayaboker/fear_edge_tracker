# FEAR Edge Tracker library

Status: Implemented, deployment validation pending. Implementation commit: 4ba609d04c96cb5887c01df2573f5bc27fd759d4.

Build a Python 3.12 single-target library based on the [upstream pipeline](https://github.com/robobe/nano_tracker/blob/03c8a85f36f50eb60fdaf71a566b397d1c80a8af/docs/edge-video-tracking-pipeline-plan.md).

1. Build the context-managed EdgeTracker API with immutable per-frame results, one pending frame, protected seed, spawned inference, capture-time Kalman prediction and correction, 0.40 s freshness, 1 s correction history, and an application-triggered restart after a 10 s stall.
2. Adapt FEAR-XS template/search graphs and staged VisDrone rectangular ONNX. Implement directional recovery, frozen reference gates, and two fresh FEAR confirmations. Use provisional FEAR score and appearance thresholds pending calibration.
3. Add interactive video replay with saved seeds, overlays, single stepping, diagnostics and opt-in background rigid compensation. Add a Toolkit Lite2 RK3588 backend with the same model decoding.
4. Verify fake-worker cadence, resets, errors, recovery and watchdog boundaries. Compare FEAR PyTorch and ONNX decoding, compare RKNN and ONNX recorded crops, and replay Car1 and Car9. Require ordered outputs and p99 submission below 33.3 ms at 30 Hz. Physical board validation is an independent deployment gate.

## Verification

- Five deterministic tests passed on Python 3.12. They cover delayed measurement, latest-frame replacement, reselection, exact freshness and watchdog boundaries, restart and reseeding, and two-confirmation recovery.
- Prepared all three ONNX and RK3588 RKNN graphs locally. The FEAR checkpoint SHA-256 is `8efe7dfd3498e385f332fd655f360a848d723f5fd77c2d433b2c084029616be5`. On the first two frames of each clip, PyTorch, ONNX, and the Toolkit2 simulator decoded identical FEAR boxes. Simulator and ONNX detector IoU on the corresponding crops was above 0.997.
- At 30 Hz, the host returned all 240 results per run. Observed p99 submission time was 1.76 ms on Car1 without compensation, 1.32 ms with compensation, and 1.13 ms on Car9 without compensation. Car9 also returned all 120 results in a native 10 Hz replay with 1.13 ms p99 submission. These are partial clip runs.
- The OpenCV replay displayed the saved seed and completed exactly one stepped frame with CPU ONNX inference.
- Score calibration and identity recovery metrics remain open pending verified labels and frame alignment. Physical RK3588 validation remains open pending access to the board.
