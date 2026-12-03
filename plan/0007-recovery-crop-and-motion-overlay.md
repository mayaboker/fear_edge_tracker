# Recovery crop checks and motion overlay

Status: Implemented and verified. Implementation commit: e99552e7dd15da18e209132cf215c6f3b1423c2a.

Retry once with a wider bounded crop biased toward the clipped edge when YOLO returns a substantially undersized target-class box touching a crop edge. Reject partial boxes and keep class checks. Coast for borderline IoU failures with consistent motion and require overlap for FEAR recovery confirmations. Draw the signed motion lookahead used by the recovery crop and report actual crop dimensions. Verify deterministic gates and the Car1 loss near frame 130.

Nine tests passed. On Car1, the frame 129 crop expanded from 71 × 79 to 106 × 118 pixels and recovered on frame 131. A later episode coasted on frame 321, entered loss on 322, and recovered on 327 after the expanded crop on frame 325. Verified the overlay arrow against the projected motion endpoints.
