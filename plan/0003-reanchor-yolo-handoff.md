# Re-anchor after an appearance-verified YOLO handoff

Status: Implemented and verified. Implementation commit: Pending.

Set the detector reset flag for every appearance-verified handoff. Reuse the existing capture-time Kalman reset, which starts at the detected box with zero velocity. Preserve the weighted correction for confidence-only matches and require two FEAR confirmations before publishing tracking. Verify the estimate matches the handoff box and replay the first Car1 loss episode.

All seven tests passed. The Car1 replay re-anchored on frame 81, had a pending first confirmation on frame 82, and returned to tracking on frame 83.
