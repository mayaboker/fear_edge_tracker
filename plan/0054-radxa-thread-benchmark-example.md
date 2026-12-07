# Document and reproduce the Radxa thread-limit benchmark

## Goal
Show the measured impact of OPENBLAS_NUM_THREADS=1 independently from OMP_NUM_THREADS=1.

## Implementation
Create a shell example that launches the same 200-frame RKNN benchmark in four fresh Python processes. Document the setup, timings, and ground-truth results.

## Interfaces and defaults
Use the board's project venv and existing Car1 benchmark. Clear inherited thread limits before setting the selected combination. Do not change runtime defaults or create benchmark log files.

## Verification
Check shell syntax, execute the example on the Radxa, and check the recorded numbers against its output.

## Status
Implemented and verified on Radxa. Implementation commit Pending.

All four cases ran on the Radxa. OpenBLAS alone reduced the median total
from 69.954 ms to 18.324 ms. The runtime API reported eight configured threads
with both limits unset and one with either limit. All cases had mean IoU 0.880.
The results and example are linked from `docs/radxa-openblas-performance.md`.
