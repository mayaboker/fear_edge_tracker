# Measure Kalman publication FPS

Status: Implemented and verified. Implementation commit: Pending.

Expose the wall-clock rate of published results containing a Kalman prediction separately from overall output FPS. Reset the Kalman rate with a new selection and show it in both replay modes and JSON Lines. Verify initialization and publication timing.

All eighteen tests passed. Verified that the rate starts after two published estimates, resets on reselection, and appears separately from source and overall output FPS.
