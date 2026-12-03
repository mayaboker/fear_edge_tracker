# Anchor low-score YOLO searches on FEAR

Status: Implemented and verified. Implementation commit: ec98045335bce43ad3cb909b02da50f3c09c4392.

Use the below-threshold FEAR box that triggers loss as the first YOLO crop anchor. Estimate velocity from successive overlapping FEAR boxes in stabilized coordinates. Keep the Kalman crop as a fallback and retain normal handoff checks. Show and log the actual crop and signed motion padding. Verify scheduling, fallback, and a Car1 replay.

Thirteen tests passed. Car1 used a 113 × 96 FEAR-anchored crop with an upper-left motion arrow at frame 344. That handoff failed the following FEAR confirmation. A later handoff passed both confirmations, restoring tracking at frame 352.
