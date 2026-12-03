# Tune Kalman center response

Status: Implemented and verified. Implementation commit: dfbac61644da8454819060f58027cca80c82be99.

Use four square pixels of center measurement variance on each axis and 6400 for the horizontal and vertical process acceleration variance. Preserve size tuning and compare Car1 with the previous values on the actual FEAR and YOLO pipeline. Run the tracker tests.

All thirteen tests passed. Over Car1 frames 300–409, the tuned run was lost for 3 frames versus 12 with the old settings. Mean post-update center gap to accepted FEAR measurements across frames 310–342 was 5.39 px versus 26.12 px, with 30 and 33 accepted frames respectively. These are replay metrics without ground-truth identity scoring.
