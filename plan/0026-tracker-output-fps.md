# Measure tracker output FPS

Status: Implemented and verified. Implementation commit: Pending.

Measure the wall-clock rate of recent published tracking results. Expose it on TrackingResult and the JSON Lines result event, and display it separately from source FPS in both replay modes. Verify clock handling and replay formatting.

All seventeen tests passed. Verified output formatting with source FPS, an unavailable rate, and a measured rate. The RKNN simulator smoke test returned a measured rate from the second result through forced loss and recovery.
