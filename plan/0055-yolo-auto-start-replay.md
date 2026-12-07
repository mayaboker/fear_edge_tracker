# Start replay automatically after YOLO acquisition

## Goal
Find the initial object with YOLO and start FEAR tracking without a confirmation key.

## Implementation
Add a model API that selects the highest-confidence detection for a requested class. Search the video until a candidate is found. Feed its original frame and box to normal replay as the seed and begin playback immediately. Preserve the frame index and subsequent replay stride.

## Interfaces and defaults
Normal replay auto-starts with either a YOLO seed or an explicit seed. Debug controls stay available. Report a clear error if the selected class is never detected.

## Verification
Test selection, multiple startup misses, frame ID and stride after acquisition, EOF, and automatic playback. Smoke-test the actual ONNX detector and tracking worker.

## Status
Implemented and verified. Implementation commit Pending.

All 37 tests passed. Real ONNX and staged Radxa RKNN smoke runs each
selected Car1 at source frame 0, seeded FEAR, and published 12 frames with no
key input. The staged smoke run did not replace the board installation.
