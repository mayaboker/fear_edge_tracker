# Explain YOLO recovery in worker.detect

## Goal
Document the recovery search flow and annotate the existing inputs and return value.

## Implementation
Use the existing inference backend and job types. Explain crop order, candidate rejection, motion and appearance checks, and the two handoff paths.

## Interfaces and defaults
Annotations and comments only. Preserve the worker response dictionary and recovery behavior.

## Verification
Run recovery and tracker tests and verify the diff.

## Status
Implemented and verified. Implementation commit Pending.

All 24 targeted recovery and tracker tests passed. The annotations resolve,
and the method's syntax tree matches the original after removing the docstring
and type hints.
