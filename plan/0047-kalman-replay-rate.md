# Publish Kalman estimates at the replay input rate

## Goal
Publish one Kalman result per retained normal replay frame and target at least 28.5 Hz on 30 FPS Car1 at stride 1 on the Radxa.

## Implementation
1. Use the existing background camera worker in normal replay. Preserve frame-aligned fitting in debug.
2. Pace replay with monotonic deadlines. Rebase on overruns and playback transitions while retaining source IDs, timestamps, and all retained frames.
3. Keep Kalman prediction and asynchronous correction semantics. Compare matched Radxa runs using existing publication and camera telemetry.

## Interfaces and defaults
Keep existing CLI options and library interfaces. At overload preserve all retained frames and report the achieved rate.

## Verification
Test pacing, stepping, stride, camera routing, slow inference, and freshness. Compare matched Car1 runs on the Radxa with the same model, seed, stride, and display setup.

## Status
Deployed and verified on Radxa. Rate target missed. Implementation commit Pending.

All 26 tests passed. Matched local ONNX Car1 runs published all 877 retained
frames in order with identical source timestamps. Kalman publication rose from
29.50 to 30.00 Hz. Pose-age p95 rose from 0 to 100 ms, and measurement-age p95
fell from 642 to 333 ms in these runs. Loss and recovery counts were 3 before
and 2 after. The Radxa was unreachable during initial local verification.

The release was subsequently deployed on the Radxa and verified against the
staged files after reboot. The deployed RKNN replay exited successfully.
Matched before/deployed runs published all 877 source frames in order. Kalman
publication improved from 20.49 to 27.06 Hz, below the 28.5 Hz target. Pose-age
p95 rose from 0 to 100 ms, and measurement-age p95 rose from 842 to 2100 ms.
Two longer test attempts were interrupted by board reboots. A completed
180-frame profile measured p95 video-decode time of 30.62 ms and overlay time
of 28.01 ms. The display calls used a headless shim, with overlay drawing
still enabled.

Artifacts are in `output/radxa-deploy-kalman.Owp2cB/`.
