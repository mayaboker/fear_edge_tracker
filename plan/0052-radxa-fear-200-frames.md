# Extend the Radxa FEAR benchmark to 200 frames

## Goal
Measure total latency, inference time, and ground-truth IoU for stabilization plus Kalman over Car1 frames 0–199.

## Implementation
Increase the shared Radxa frame budget to 200 and update the tests and documentation. Run the Kalman variant with the same unset thread limits as the previous run.

## Interfaces and defaults
Keep frame 0 as the template and cold sample. Report warm timing and IoU over frames 1–199. Preserve summary-only output.

## Verification
Run the unit suite and the Radxa benchmark.

## Status
Implemented and verified on Radxa. Implementation commit Pending.

All 34 tests passed. The Radxa run measured 48.814 ms warm median total and
25.091 ms warm median inference. Mean IoU was 0.880, with 199/199 evaluated
frames meeting IoU ≥ 0.50. Both thread-limit variables were unset.
