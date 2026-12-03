# Show FEAR score in the replay status line

Status: Implemented and verified. Implementation commit: ec98045335bce43ad3cb909b02da50f3c09c4392.

Add a fixed-width FEAR score for the displayed frame in both replay modes. Use a dash when that frame has no tracker score. Keep FPS padding and status at the end. Check formatting and frame matching.

Verified the frame 312 score in both replay modes, a dash for a stale score, and all twelve tracker tests.
