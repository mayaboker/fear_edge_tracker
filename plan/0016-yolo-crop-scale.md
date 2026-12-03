# Increase the minimum YOLO crop

Status: Implemented and verified. Implementation commit: dfbac61644da8454819060f58027cca80c82be99.

Set the minimum primary crop to four times the reference dimensions and the clipped-candidate retry minimum to five times, so the retry can still expand. Preserve the frame cap and verify crop geometry and existing tests.

Verified 80 × 120 and 100 × 150 crops for a 20 × 30 reference with no motion or uncertainty padding. All thirteen tests passed.
