# Document the inference worker entry point

## Goal
Explain the worker lifecycle and give `run_worker()` explicit types.

## Implementation
Annotate the pipe, backend factory, recovery thresholds, and return type. Describe job dispatch, the template cache, messages, and cleanup in the docstring.

## Interfaces and defaults
Documentation and annotations only. Preserve the worker protocol and behavior.

## Verification
Resolve the annotations and check that the executable method body is unchanged. Run the test suite.

## Status
Implemented and verified. Implementation commit Pending.

All 41 tests passed. The annotations resolved and the executable function
body matched the original syntax tree.
