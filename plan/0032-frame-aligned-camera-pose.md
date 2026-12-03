# Align camera compensation with replay frames

Status: Implemented and tested. Jump reduction target partially met. Implementation commit: Pending.

Fit camera motion before submitting each retained replay frame. Attach the prepared pose to publication and inference while preserving the library's background path. Reset on reseed, hold on failed fits, and rebase the reference after long gaps. Verify Car1 frames 440–465 and replay cadence.

CPU Car1 at stride 2 maintained 15 Hz. Frames 440–465 had 8 lost outputs with background compensation and 0 with prepared poses. The peak pose-induced step fell from 99.3 to 54.2 px, a 45% reduction against the planned 50% target. Pose age was zero throughout the segment. The staged Radxa test ran at 14.98 Hz with zero lost outputs in the segment and a 42.5 ms 95th-percentile pose fit. The board deployment was not replaced. All 20 unit tests passed.
