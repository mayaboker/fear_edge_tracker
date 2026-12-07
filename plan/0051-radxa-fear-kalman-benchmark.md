# Benchmark stabilized FEAR with Kalman on Radxa

## Goal
Measure the latency and ground-truth IoU of a FEAR search driven by Kalman predictions and frame-aligned camera poses.

## Implementation
Add a third Radxa command using the same Car1 frames, seed, models, and ground truth. Predict in stabilized coordinates, project into the frame for FEAR search, and correct with confident FEAR boxes mapped into stabilized coordinates. Measure prediction and correction together as the Kalman stage. Include stabilization and Kalman in total latency.

## Interfaces and defaults
Preserve the fixed-box and stabilization-only commands. Use the existing FEAR confidence threshold. Use ground truth solely for the seed and scoring, and score raw FEAR boxes for comparison with the earlier benchmarks. Print one summary and create no log files.

## Verification
Test coordinate transforms, accepted and rejected corrections, and timing arithmetic. Rerun the benchmarks on Radxa if reachable.

## Status
Implemented and verified on Radxa. Implementation commit Pending.

All 34 tests passed. With OpenBLAS and OpenMP limited to one thread in each
board run, warm median totals were 14.613 ms for fixed search, 17.840 ms for
stabilization alone, and 18.030 ms for stabilized Kalman-guided search.
The Kalman stage took 0.340 ms median. Mean IoU was 0.831, 0.374, and 0.889
respectively, with 99/99 warm predictions reaching IoU ≥ 0.50 in the Kalman
run. An initial run without explicit thread limits had a 65.748 ms median
total in the Kalman variant.
