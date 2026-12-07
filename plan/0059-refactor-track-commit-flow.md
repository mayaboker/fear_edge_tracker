# Clarify the FEAR result commitment flow

## Goal
Make the acceptance, rejection, and recovery steps in `_commit_track()` easier to follow.

## Implementation
Keep eligibility and rejection reasons visible in the main method. Extract the state updates for rejected and accepted results. Comment on recovery hints and confirmation order.

## Interfaces and defaults
Keep the existing signature, return labels, thresholds, and state transitions.

## Verification
Run the test suite, including confidence, jump detection, recovery hint, and confirmation tests.

## Status
Implemented and verified. Implementation commit Pending.

All 38 tests passed, including lost-state confirmations, weak FEAR hints,
and repeated YOLO misses. git diff --check passed.
