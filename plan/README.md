# Implementation plans

- [0001 Edge tracker library](0001-edge-tracker-library.md) — FEAR-XS runtime and replay. Implemented, deployment validation pending. Commit 4ba609d04c96cb5887c01df2573f5bc27fd759d4.

- [0002 Replay debugger](0002-replay-debugger.md) — Frame-exact loss inspection. Implemented and verified. Commit 4ba609d04c96cb5887c01df2573f5bc27fd759d4.

- [0003 Re-anchor YOLO handoff](0003-reanchor-yolo-handoff.md) — Reset stale motion on an appearance-verified detection. Implemented and verified. Commit 286218ddfe0f9df0dab4b28dfa5ac1280d543bef.

- [0004 Library parameters](0004-library-parameters.md) — Shared pipeline settings. Implemented and verified. Commit 286218ddfe0f9df0dab4b28dfa5ac1280d543bef.

- [0005 Replay FPS and detections](0005-replay-fps-and-detections.md) — Source FPS and YOLO candidate overlays. Implemented and verified. Commit 286218ddfe0f9df0dab4b28dfa5ac1280d543bef.

- [0006 Fullscreen annotation seed](0006-fullscreen-annotation-seed.md) — Start Debug Car1 with the first annotated target. Implemented and verified. Commit 286218ddfe0f9df0dab4b28dfa5ac1280d543bef.

- [0007 Recovery crop and motion overlay](0007-recovery-crop-and-motion-overlay.md) — Reject partial handoffs and explain crop placement. Implemented and verified. Commit e99552e7dd15da18e209132cf215c6f3b1423c2a.

- [0008 Optional tracker IoU loss](0008-optional-tracker-iou-loss.md) — Make tracking overlap an optional loss trigger. Implemented and verified. Commit 11c638efa0261056923d8ba15e764a697b913c24.

- [0009 Optional FEAR motion gate](0009-optional-fear-motion-gate.md) — Allow confidence-led FEAR tracking experiments. Implemented and verified. Commit 11c638efa0261056923d8ba15e764a697b913c24.

- [0010 Replay status label](0010-replay-status-label.md) — Align FPS and place status last. Implemented and verified. Commit 11c638efa0261056923d8ba15e764a697b913c24.

- [0011 FEAR confidence recovery hint](0011-fear-confidence-recovery-hint.md) — Guide YOLO with consistent rejected FEAR boxes. Implemented and verified. Commit ec98045335bce43ad3cb909b02da50f3c09c4392.

- [0012 Replay tracker score](0012-replay-tracker-score.md) — Show frame-matched FEAR confidence in the status line. Implemented and verified. Commit ec98045335bce43ad3cb909b02da50f3c09c4392.

- [0013 Immediate low-confidence recovery](0013-immediate-low-confidence-recovery.md) — Schedule YOLO on the first valid below-threshold FEAR score. Implemented and verified. Commit ec98045335bce43ad3cb909b02da50f3c09c4392.

- [0014 FEAR-anchored YOLO search](0014-fear-anchored-low-score-search.md) — Use the low-score FEAR box and measured motion for the first crop. Implemented and verified. Commit ec98045335bce43ad3cb909b02da50f3c09c4392.

- [0015 Kalman center tuning](0015-kalman-center-tuning.md) — Follow reliable center measurements more closely. Implemented and verified. Commit dfbac61644da8454819060f58027cca80c82be99.

- [0016 YOLO crop scale](0016-yolo-crop-scale.md) — Increase minimum recovery crop to 4×. Implemented and verified. Commit dfbac61644da8454819060f58027cca80c82be99.

- [0017 YOLO replay seed](0017-yolo-replay-seed.md) — Confirm the proposed YOLO target before normal playback. Implemented and verified. Commit e1a0c387f6c59dd5128f811c167b7590a58c3c34.

- [0018 Remove disabled tracking gates](0018-remove-disabled-tracking-gates.md) — Simplify confidence-led FEAR tracking while retaining recovery checks. Implemented and verified. Commit 9229d9b8b68993ae0c4788b3233264c2f2988d4b.

- [0019 Car9 replay task](0019-car9-replay-task.md) — Start Car9 in normal replay. Implemented and verified. Commit pending.

- [0020 Project architecture document](0020-project-architecture-doc.md) — Explain the library and data flow. Implemented and verified. Commit pending.

- [0021 Continuous replay overlay](0021-continuous-replay-overlay.md) — Show the raw FEAR box and continue playback through loss. Implemented and verified. Commit pending.

- [0022 Kalman process noise A/B](0022-kalman-process-noise-ab.md) — Compare center process noise on Car1 and Car9. Evaluated, existing default retained. Commit pending.

- [0023 Tracker jump recovery](0023-tracker-jump-recovery.md) — Search from the last trusted FEAR position after a jump. Implemented and verified. Commit pending.

- [0024 RK3588 FP16 simulator](0024-rk3588-fp16-simulator.md) — Convert and verify models and add simulator replay. Implemented and verified. Commit pending.

- [0025 YOLO occlusion handoff](0025-yolo-occlusion-handoff.md) — Reject small distractors and use motion to resolve recovery ties. Implemented and verified. Commit pending.

- [0026 Tracker output FPS](0026-tracker-output-fps.md) — Measure and display the result publication rate. Implemented and verified. Commit pending.

- [0027 Kalman publication FPS](0027-kalman-publication-fps.md) — Report the rate of results carrying a Kalman prediction. Implemented and verified. Commit pending.

- [0028 Debug Kalman trajectory](0028-debug-kalman-trajectory.md) — Draw the last 60 estimate centers in debug replay. Implemented and verified. Commit pending.

- [0029 Car1 RKNN simulator replay](0029-car1-rknn-simulator-replay.md) — Add source-paced simulator playback. Implemented and verified. Commit pending.

- [0030 Half-rate replay input](0030-half-rate-replay-input.md) — Select replay input at full, half, third, or quarter source cadence. Implemented and verified. Commit pending.

- [0031 Pipeline data flow](0031-pipeline-data-flow.md) — Separate ingress, scheduling, and measurement commit while preserving FEAR behavior. Implemented. Hardware verification pending. Commit pending.

- [0032 Frame-aligned camera pose](0032-frame-aligned-camera-pose.md) — Estimate camera motion before replay submission. Implemented and tested. Commit pending.

- [0033 Floorplan setup](0033-floorplan-setup.md) — Install the plugin and document local map generation and launch. Implemented. Commit pending.

- [0034 Operational logging](0034-operational-logging.md) — Host-controlled Loguru diagnostics. Implemented and verified. Commit Pending.

- [0035 Tracking recovery guide](0035-tracking-recovery-guide.md) — Explain Car1 loss, YOLO search, and FEAR confirmation with screenshots. Implemented and verified. Commit Pending.

- [0036 Project JSONL output](0036-project-jsonl-output.md) — Save VS Code task logs under project output. Implemented and verified. Commit Pending.

- [0037 Hide low-confidence FEAR boxes](0037-hide-low-confidence-fear-box.md) — Hide rejected low-score orange measurements in replay and debug. Implemented and verified. Commit Pending.

- [0038 Car1 replay JSONL](0038-car1-replay-jsonl.md) — Enable project output logs for plain Replay Car1. Implemented and verified. Commit Pending.

- [0039 Replay pipeline diagram](0039-replay-pipeline-diagram.md) — Show stabilization, FEAR, and YOLO in the architecture guide. Implemented and verified. Commit Pending.

- [0040 FEAR INT8 conversion](0040-fear-int8.md) — Export and validate the FEAR INT8 pair. Implemented and verified. Commit Pending.

- [0041 Tracker status enum](0041-tracker-status-enum.md) — Publish and use documented tracker status members. Implemented and verified. Commit Pending.

- [0042 Separate inference engines](0042-separate-inference-engines.md) — Isolate runtime ownership and measure FEAR stages. Implemented. Commit Pending.

- [0043 Headless FEAR performance benchmark](0043-fear-performance-benchmark.md) — Record comparable FEAR stage timing across engines and hardware. Implemented. Commit Pending.

- [0044 RK3588 FEAR optimization trials](0044-rk3588-fear-optimization.md) — Measure ten board-side performance and IoU variants. Complete. Commit Pending.

- [0045 Radxa application timing](0045-radxa-application-timing.md) — Correlate FEAR search, template refresh, and whole-job latency. Complete. Commit Pending.

- [0046 Retry YOLO before FEAR](0046-yolo-retry-before-fear.md) — Stay in detector recovery until YOLO supplies an accepted box. Complete. Commit Pending.

- [0047 Kalman replay rate](0047-kalman-replay-rate.md) — Publish estimates per retained frame using background camera fitting and deadline pacing. Deployed and verified on Radxa. Rate target missed. Commit Pending.

- [0048 Separate debug and telemetry](0048-separate-debug-telemetry.md) — Move debug flow and rich diagnostics off the production tracker path. Implemented locally. Radxa verification pending. Commit Pending.

- [0049 Radxa FEAR first 100 frames](0049-radxa-fear-first-100.md) — Print latency and ground-truth IoU for a fixed headless Car1 run. Implemented and verified on Radxa. Commit Pending.

- [0050 Radxa FEAR stabilization benchmark](0050-radxa-fear-stabilization-benchmark.md) — Include camera stabilization in headless FEAR search timing. Implemented and verified on Radxa. Commit Pending.

- [0051 Radxa FEAR with Kalman](0051-radxa-fear-kalman-benchmark.md) — Measure stabilized Kalman-guided FEAR search and ground-truth IoU. Implemented and verified on Radxa. Commit Pending.

- [0052 Radxa FEAR 200 frames](0052-radxa-fear-200-frames.md) — Measure stabilized Kalman-guided FEAR over the first 200 Car1 frames. Implemented and verified on Radxa. Commit Pending.

- [0053 Radxa replay thread limits](0053-radxa-replay-thread-limits.md) — Set OpenBLAS and OpenMP thread limits in the VS Code task. Implemented and verified. Commit Pending.

- [0054 Radxa thread benchmark example](0054-radxa-thread-benchmark-example.md) — Isolate OpenBLAS and OpenMP effects on FEAR replay timing. Implemented and verified on Radxa. Commit Pending.

- [0055 YOLO automatic replay startup](0055-yolo-auto-start-replay.md) — Search until YOLO finds the requested class, then start FEAR automatically. Implemented and verified. Commit Pending.

- [0056 Frame-aligned replay camera poses](0056-restore-frame-aligned-replay-poses.md) — Fit camera motion before publishing each replay frame. Implemented and verified. Commit Pending.

- [0057 Replay startup log lines](0057-replay-search-tracking-logs.md) — Show the transition from YOLO search to FEAR tracking. Implemented and verified. Commit Pending.

- [0058 Document FEAR result commitment](0058-document-commit-track.md) — Explain acceptance, recovery, and `_commit_track()` inputs. Implemented and verified. Commit Pending.

- [0059 Clarify FEAR commitment flow](0059-refactor-track-commit-flow.md) — Separate acceptance and rejection state updates. Implemented and verified. Commit Pending.

- [0060 Type FEAR result commitment](0060-type-commit-track.md) — Annotate the inputs and return type of `_commit_track()`. Implemented and verified. Commit Pending.

- [0061 Type the track response](0061-track-response-dataclass.md) — Give only the FEAR commit response a typed dataclass. Implemented and verified. Commit Pending.

- [0062 Type worker result dispatch](0062-type-commit-dispatch.md) — Annotate the `TrackerCore._commit()` signature. Implemented and verified. Commit Pending.

- [0063 Inference job mode enum](0063-inference-job-mode-enum.md) — Replace internal job mode strings with a typed enum. Implemented and verified. Commit Pending.

- [0064 Shared inference response type](0064-share-inference-response-type.md) — Use one dataclass through both commit methods. Implemented and verified. Commit Pending.

- [0065 Tracker decision enum](0065-tracker-decision-enum.md) — Replace internal decision literals with typed outcomes. Implemented and verified. Commit Pending.

- [0066 Document worker detection](0066-document-worker-detect.md) — Explain the YOLO recovery flow and annotate `worker.detect()`. Implemented and verified. Commit Pending.

- [0067 Typed YOLO recovery result](0067-typed-yolo-recovery-result.md) — Return a dataclass from `worker.detect()` and preserve its wire format. Implemented and verified. Commit Pending.

- [0068 Document the inference worker](0068-document-inference-worker.md) — Annotate and explain the subprocess entry point. Implemented and verified. Commit Pending.

- [0069 Typed inference process results](0069-typed-inference-process-result.md) — Carry one typed result through the worker and tracker. Implemented and verified. Commit Pending.
