# Use consistent rejected FEAR boxes as a recovery hint

Status: Implemented and verified. Implementation commit: ec98045335bce43ad3cb909b02da50f3c09c4392.

Keep the tracker confidence threshold. Collect consecutive plausible low-confidence FEAR observations as search evidence without correcting Kalman. Require appearance, overlap, and direction agreement. Try one wider capped hint crop after the regular YOLO attempts miss. Keep detector identity checks and verify the frame 312–313 transition on Car1.

All twelve tests passed. Car1 qualified the hint on frame 312, used the 129 × 93 fallback crop on frame 313, and returned to tracking on frame 315 after two FEAR confirmations.
