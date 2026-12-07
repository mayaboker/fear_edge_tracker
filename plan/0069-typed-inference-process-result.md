# Keep inference results typed across the worker process

## Goal
Use one typed inference result from worker execution through tracker commit. Convert it to a dictionary only for replay inspection and telemetry.

## Implementation
Generalize the existing recovery result to cover seed, track, detection, and errors. Send it through the inference pipe and consume it directly in the tracker. Keep detailed diagnostics optional and retain the existing RecoveryResult name for callers.

## Interfaces and defaults
The internal inference pipe carries an InferenceResult. Public results and JSONL retain their existing keys, optional values, and string decisions.

## Verification
Run the full suite, including spawned worker and JSONL checks. Verify that typed results survive pickling and preserve optional keys.

## Status
Implemented and verified. Implementation commit Pending.

All 42 tests passed. Spawned worker, recovery, serialization, and JSONL
checks confirmed compatible decision records.
