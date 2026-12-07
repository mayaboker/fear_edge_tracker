# Annotate FEAR result commitment

## Goal
Make the `_commit_track()` argument and return types explicit.

## Implementation
Use the existing worker job and bounding-box types. Annotate the heterogeneous response dictionary, measurement age, and decision label.

## Interfaces and defaults
Annotations only. Preserve tracking behavior.

## Verification
Resolve the annotations at runtime and check the diff.

## Status
Implemented and verified. Implementation commit Pending.
