# Type the FEAR track response argument

## Goal
Use a typed response inside `_commit_track()` without changing the worker protocol, seed and YOLO handling, or decision dictionaries.

## Implementation
Wrap only the FEAR response in a private dataclass after the seed and detector branches. Read typed confidence, appearance, and error fields while writing diagnostics to the original dictionary.

## Interfaces and defaults
Keep other method arguments, thresholds, return labels, and telemetry keys unchanged.

## Verification
Run the full suite and verify accepted, invalid-box, and inference-error responses through the existing JSONL boundary.

## Status
Implemented and verified. Implementation commit Pending.

All 39 tests passed. The JSONL regression checks accepted, invalid-box, and
inference-error decisions against the public inspection records.
