# Use an enum for tracker decisions

## Goal
Make the finite set of internal tracker decisions explicit and type checked.

## Implementation
Add a string enum for commit outcomes and use its members throughout tracker logic. Publish the existing string values at the replay and telemetry boundary.

## Interfaces and defaults
Preserve decision labels, reason strings, and tracking state transitions.

## Verification
Run the full suite and verify that public decisions and JSONL still contain plain strings.

## Status
Implemented and verified. Implementation commit Pending.

All 39 tests passed. Inspection and JSONL regression checks retained
plain-string decision values.
