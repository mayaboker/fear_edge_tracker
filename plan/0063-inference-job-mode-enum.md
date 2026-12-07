# Use an enum for inference job modes

## Goal
Use a typed job mode for seed, FEAR track, and YOLO detect jobs.

## Implementation
Define a string enum for job modes and update scheduling, worker dispatch, and replay previews to use it. Convert to plain strings at inspection and telemetry boundaries.

## Interfaces and defaults
Preserve the existing mode names and tracking behavior.

## Verification
Run the full suite and verify that decisions and logs retain plain string mode names.

## Status
Implemented and verified. Implementation commit Pending.

All 39 tests passed, including spawned inference, debug previews, and
the JSONL comparison with plain-string mode values.
