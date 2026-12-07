# Headless FEAR performance benchmark

## Goal
Produce comparable timing logs across ONNX Runtime, RKNN Lite, and RKNN simulation using the same headless FEAR workload.

## Implementation
1. Add the native runtime call checkpoint to each engine and support per-instance track timing.
2. Add a benchmark command that loads only the FEAR graphs, uses frame zero as the reference, and repeats the seed box as the search input.
3. Record startup, template, cold search, and warm frame timings in JSONL with workload and hardware metadata, then document the comparison workflow.

## Interfaces and defaults
The benchmark takes video, seed JSON, engine, model directory, hardware label, and output path as positional arguments. Existing tracking return values and timing defaults stay the same. The benchmark skips 10 warm-up frames after the cold search and measures up to 300 subsequent frames. It records predicted boxes and scores for inspection. Ground-truth scoring and full tracker evaluation are outside this plan.

## Verification
Exercise timing arithmetic, benchmark frame selection, summaries, and invalid inputs. Run the same clip with ONNX and RKNN simulation and compare the logs. Verify RKNN Lite on board hardware if available.

## Status
Implemented. Implementation commit Pending.

All 23 unit tests passed. Real ONNX and RKNN simulator runs used the same 18-frame
Car1 clip, seed box, and input artifact hashes. Their JSONL logs recorded the
same warm frame indices (12–17), excluded cold and warm-up frames from summary
statistics, and passed timing arithmetic checks. Physical RK3588 verification
remains pending.
