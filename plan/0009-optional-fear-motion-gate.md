# Optional FEAR motion gate

Status: Implemented and verified. Implementation commit: 11c638efa0261056923d8ba15e764a697b913c24.

Add a library switch for the FEAR motion gate and set it off for the requested experiment. Keep recording the distance, preserve the independent IoU and FEAR confidence checks, and keep motion checks for YOLO's confidence-only handoff. Verify a high-score jump is accepted with both FEAR geometry loss gates off and that low confidence still coasts.

All eleven tests passed. The new test accepts a high-confidence observation outside the motion gate when both geometry loss gates are off, then rejects a low-confidence observation.
