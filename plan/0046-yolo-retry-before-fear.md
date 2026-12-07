# Retry YOLO before FEAR confirmation

## Goal
Keep YOLO in control of recovery while no detector box has been accepted.

## Implementation
Keep the detector turn after a miss or rejected result and resume FEAR confirmation only after an accepted detector correction. Update recovery documentation and tests.

## Interfaces and defaults
No new interface or setting. Keep the estimate, trusted template, and LOST status on a missed detection. Preserve the existing FEAR confirmation criteria after handoff.

## Verification
Test consecutive YOLO misses, successful handoff, and subsequent FEAR confirmation. Run the full unit suite.

## Status
Complete. Implementation commit Pending.

All 23 unit tests passed. The recovery regression covers consecutive detector
misses, a successful detector handoff, and FEAR confirmation on the next job.
