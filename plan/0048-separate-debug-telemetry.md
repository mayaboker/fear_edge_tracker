# Separate debug replay and telemetry

## Goal
Keep tracking and recovery shared while normal production avoids debug state and rich instrumentation work.

## Implementation
Extract a submission policy and debug session, move the debug UI and prepared camera into separate modules, and move the JSONL writer into telemetry. Capture detailed candidate and decision records only when requested.

## Interfaces and defaults
Preserve legacy debug submission and snapshot calls, EdgeLog imports, and detailed JSONL fields. Normal library tracking and replay capture compact decisions. Logging and explicit diagnostics opt in to detailed records.

## Verification
Check scheduling and output equivalence, legacy debug behavior and lean-path work. Run matched headless Radxa Car1 replay and score frame-aligned ground truth when reachable.

## Status
Implemented locally. Radxa verification pending. Implementation commit Pending.

All 29 unit tests passed. Deterministic production, detailed, and debug flows
produced the same tracking and recovery outcomes. Lean-path tests verified
that publication serialization, diagnostic-only motion distance, and candidate
record allocation were skipped. Normal replay imported no debug modules.

The matched local ONNX Car1 runs with logging enabled each published all 877
frames at 30.00 Hz. Tracking worker median/p95 was 11.50/14.92 ms before and
12.16/15.49 ms after. Mean ground-truth IoU was 0.699 before and 0.698 after.
These logged runs do not measure the lean-mode speedup. The Radxa was
unreachable over SSH on repeated attempts.
Results are in `output/debug-refactor.Pj4Lkm/comparison.json`.
