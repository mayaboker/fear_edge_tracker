# Hide low-confidence FEAR boxes

- Goal: hide the orange FEAR measurement when its confidence is below the tracker threshold.
- Steps: share the display check between replay and debug, preserve the score and status, and update the README.
- Scope and defaults: display only. Use the inference decision's threshold with the configured tracker default as a fallback. No interface changes.
- Verification: both overlays passed threshold and missing-score checks. All 20 unit tests passed.
- Status: Implemented and verified.
- Implementation commit: Pending.
