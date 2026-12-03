# Prevent false YOLO handoffs after occlusion

Status: Implemented and verified. Implementation commit: Pending.

Reject undersized motion-inconsistent candidates and resolve a close regular-recovery appearance tie only when one contender has consistent motion and enough detector confidence. Preserve stricter identity-jump recovery and verify the RKNN Car1 pole sequence.

All 16 tests passed. RKNN Car1 selected the silver car with the motion tie-break on frame 519. Both FEAR confirmations aligned on the silver car at frames 520 and 521. Frame 588 was tracking, and the earlier identity jump was still rejected at 356 and recovered at 359.
