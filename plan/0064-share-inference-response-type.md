# Share the inference response type across commit methods

## Goal
Pass the same typed dataclass to `_commit()` and `_commit_track()`.

## Implementation
Wrap each response once when the tracker reads it. Use typed result fields in both commit methods and retain the original dictionary for diagnostic writes and publication.

## Interfaces and defaults
Keep the worker wire format, public decision dictionaries, and JSONL fields.

## Verification
Run the full suite and verify the two commit annotations name the same type.

## Status
Implemented and verified. Implementation commit Pending.

Both response annotations resolve to the same type. All 39 tests passed.
