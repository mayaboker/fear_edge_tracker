# Return a typed YOLO recovery result

## Goal
Make `worker.detect()` return a typed object that carries the box and handoff details.

## Implementation
Define a recovery result and optional trace dataclass. Return them from detection and convert to the existing response record immediately before the worker sends it.

## Interfaces and defaults
Keep worker protocol and JSONL keys. Preserve successful handoffs, empty detection results, and diagnostics capture behavior.

## Verification
Test verified handoff, confidence fallback, no match, lean recovery, and the spawned worker path.

## Status
Implemented and verified. Implementation commit Pending.

All 41 tests passed. Confidence-only handoff retains its false flags at the
worker boundary, and no-match responses retain their optional trace fields.
