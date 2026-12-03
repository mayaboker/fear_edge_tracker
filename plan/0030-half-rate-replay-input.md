# Feed one frame per pair into the tracker

Status: Implemented and verified. Implementation commit: Pending.

## Input and timing

- Use `REPLAY_FRAME_STRIDE` in the parameters module for both example replay modes and all inference backends. Default to 2 and allow 1 for full-rate replay.
- Select retained frames before tracker submission. Keep original source frame IDs and timestamps. Align retention with an explicit seed's frame parity and submit the cached YOLO seed frame once.
- Pace normal replay at source FPS divided by stride. Advance debug stepping and recovery previews by one retained frame. Show source, input, and measured Kalman FPS in the status line.

## Verification

- All 18 unit tests passed.
- Replay checks covered full rate, half rate, cached frame zero, odd seed alignment, end of file, and debug step and preview timing.
- RKNN Car1 replay published 60 results for source frames 0 through 118 in increments of 2, with original timestamps. Its input cadence was 15 Hz and median measured Kalman output was 14.37 FPS.

## Third-rate and quarter-rate replay

Extend the existing parameter to strides 3 and 4. Verified frame selection, seed alignment, and input cadence for all four strides in both replay modes.

## Scale the YOLO recovery window

Pass the replay stride to the tracker as a recovery crop scale. Apply it to the width and height of each YOLO recovery crop around its existing center and fit the result inside the frame. Use the same geometry for debug previews and worker inference. Verify scales 1 through 4 and crops near image edges.

Verified crop scales 1 through 4, worker input dimensions against reported crops, and a crop limited by the frame edges. All 18 unit tests passed.
