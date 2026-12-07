# Summarize the first 100 Car1 FEAR searches on Radxa

## Goal
Measure preprocessing, inference, postprocessing, and total FEAR search latency, and compare the output with Car1 ground truth.

## Implementation
Add a headless RKNN script using the existing FEAR timing probes. Build the template from the frame-zero annotation and use that box for every search. Match annotations by stored frame index. Print one end-of-run summary with cold and warm latency and warm IoU.

## Interfaces and defaults
No arguments or output file. Measure frames 0–99 and aggregate frames 1–99. Report success at IoU ≥ 0.50. Keep the existing long benchmark.

## Verification
Test exact inputs, annotation alignment, timing arithmetic, seed exclusion, missing data, and summary output. Run the script on Radxa when reachable.

## Status
Implemented and verified on Radxa. Implementation commit Pending.

All 31 unit tests passed. The Radxa run printed only the summary. Warm median
latency was 4.307 ms preprocessing, 10.080 ms inference, 0.160 ms
postprocessing, and 14.561 ms total. The cold total was 22.850 ms. Mean IoU
was 0.831 and 95 of 99 warm-frame predictions met IoU ≥ 0.50.
