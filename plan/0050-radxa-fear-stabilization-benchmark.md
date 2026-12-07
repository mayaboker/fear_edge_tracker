# Benchmark FEAR with camera stabilization on Radxa

## Goal
Measure synchronous camera stabilization as a separate checkpoint and include its cost in total FEAR search latency.

## Implementation
Add a second headless command using the same first 100 Car1 frames, template, models, and ground truth as the existing benchmark. Reuse frame-exact camera pose estimation and project the seed box into each current image. Mask the last predicted target while fitting camera motion. Time the pose fit and box projection before FEAR preprocessing. Add it to the measured FEAR total and print one end-of-run summary.

## Interfaces and defaults
Keep the original command and its four timing rows. The new command adds a stabilization row and creates no log file. Evaluate output boxes in current-frame pixels against same-frame annotations.

## Verification
Test checkpoint boundaries, total arithmetic, and image-space scoring. Run both commands on Radxa when reachable.

## Status
Implemented and verified on Radxa. Implementation commit Pending.

All 32 tests passed. On Radxa, warm median stabilization was 3.358 ms.
Warm total was 17.826 ms with stabilization and 15.006 ms without it.
Mean ground-truth IoU was 0.374 with the projected fixed search box and
0.831 with the fixed image-space search box.
