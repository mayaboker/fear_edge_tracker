# Annotate worker result dispatch

## Goal
Make the `TrackerCore._commit()` input and return types explicit.

## Implementation
Annotate the existing worker job, response dictionary, and decision label.

## Interfaces and defaults
Annotations only. Keep result handling and telemetry behavior.

## Verification
Resolve the annotations at runtime and verify the diff.

## Status
Implemented and verified. Implementation commit Pending.
