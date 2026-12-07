# RK3588 FEAR optimization trials

## Goal
Find a faster RK3588 FEAR configuration while preserving held-out Car1 box IoU.

## Implementation
Run an FP16 AUTO baseline and ten candidate trials on the same Radxa board. Evaluate core selection, the existing INT8 pair, and two experimental FP16 search exports. Use the previous annotation for the search box and the current annotation for IoU. The source video is 30 FPS and annotations are 10 FPS. Use the first box to build a cached template and evaluate source frames 303–750 at stride three. Repeat the ten variants with a cached template from the previous annotated frame after the initial frame-zero template produced weak ground-truth accuracy. Measure warm per-frame latency, ground-truth IoU, and box agreement with the baseline. Repeat baseline and the leading qualifying candidate.

## Interfaces and defaults
Keep the model interface and installed checkout intact. Stage trial scripts and files in an isolated board directory. Require both mean IoU and IoU ≥ 0.50 success rate to match or exceed the baseline from the same workload.

## Verification
Report all ten trials, export or device errors, latency and accuracy, and promotion decision.

## Status
Complete. Implementation commit Pending.

The Radxa completed all ten variants on both template protocols and repeat
checks for FP16 AUTO and both multi-core masks. All comparisons used the same
150 annotated searches. FP16 cores 0+1 and 0+1+2 reproduced every baseline box.
Cores 0+1 had the lower median search latency in the initial run and in the
refreshed-template repeat. INT8 changed the boxes and lowered ground-truth mean
IoU with the fixed template. No deployed model or runtime default was changed.
Raw output is in `output/rk3588-optimize.7IePKe/comparison.json`.
