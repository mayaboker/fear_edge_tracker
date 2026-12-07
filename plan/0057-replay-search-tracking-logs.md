# Show replay search and tracking startup in the terminal

## Goal
Make automatic YOLO acquisition and the transition to FEAR tracking visible.

## Implementation
Log when replay starts searching with YOLO. Log FEAR tracking startup after a fresh seed is committed.

## Interfaces and defaults
Use Loguru informational messages. Keep replay behavior and the JSONL schema.

## Verification
Run a headless Car1 ONNX replay and verify message ordering.

## Status
Implemented and verified. Implementation commit Pending.

The Car1 ONNX smoke run logged search startup, selection, and FEAR tracking
startup in that order.
