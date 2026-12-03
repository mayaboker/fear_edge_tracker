# Add Car1 RKNN simulator replay

Status: Implemented and verified. Implementation commit: Pending.

Add a regular replay task using the RKNN Toolkit2 simulator environment. Confirm the first-frame YOLO suggestion with Space and write a fresh JSON Lines log. Verify source-paced publication and asynchronous inference in a desktop smoke test.

Desktop smoke test held frame zero until Space, then produced 120 ordered results and 64 inference decisions. Median Kalman output was 28.74 FPS with a 30 FPS source.
