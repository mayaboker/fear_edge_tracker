# Restore frame-aligned camera poses in normal replay

## Goal
Use a pose fitted for the retained frame before publishing its Kalman prediction.

## Implementation
Share the synchronous camera fitter between the normal and debug replay loops. Submit the fitted pose with the same source frame, preserving the previous fallback when a fit fails. Keep automatic YOLO startup and existing replay pacing.

## Interfaces and defaults
Apply when replay camera compensation is enabled. Library callers can still select background or externally prepared poses. No new CLI option.

## Verification
Test prepared pose attachment and camera modes. Check pose age and camera fitting using staged Radxa replay.

## Status
Implemented and verified. Implementation commit Pending.

All 38 tests passed. Staged Radxa replay published 120 frames with automatic
YOLO startup. All 119 post-seed estimates used a successful fit from the same
frame, with zero pose age. The staging run bypassed GUI pacing and did not
replace the installed board version.
