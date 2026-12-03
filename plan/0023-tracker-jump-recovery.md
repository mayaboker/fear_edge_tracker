# Recover from FEAR identity jumps

Status: Implemented and verified. Implementation commit: Pending.

Guard accepted FEAR measurements with recent accepted box motion and appearance-drop checks. Recover from the last accepted FEAR position with the trusted template frozen, while preserving debug and replay controls. Verify Car1 frames 355–357, recovery confirmations, and Car9.

Thirteen tests passed. Car1 rejected the jump on frame 356 (1.266 box diagonals, 0.165 appearance drop), searched from the frame-355 FEAR box on frame 357, and returned to tracking on frame 359. Car9 retained its two existing loss episodes at frames 264 and 439.
