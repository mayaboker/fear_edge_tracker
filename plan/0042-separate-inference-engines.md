# Separate inference engines

## Goal
Give ONNX, RKNN Lite and RKNN simulation independent runtime ownership and measure FEAR tracking stages consistently.

## Implementation
1. Extract engine modules and select one when constructing Models in the worker.
2. Preserve detector-only construction and the export helper import.
3. Add optional per-frame FEAR timings to structured telemetry.

## Interfaces and defaults
Preserve engine names and the template, track, detect and close interfaces. Disable timing by default.

## Verification
Run unit tests and check runtime selection, detector-only loading, lifecycle and timing with controlled inputs. Native hardware checks depend on available runtimes and artifacts.

## Status
Implemented. Implementation commit Pending.

All 20 unit tests passed. Real ONNX and RKNN simulator graphs passed FEAR
tracking and detector-only smoke checks. The spawned ONNX worker produced
JSONL timing records, and a mocked RKNN Lite startup failure released both
sessions. Board-side inference and cross-device performance remain unverified.
