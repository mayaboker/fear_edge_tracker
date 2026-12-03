# Draw the last 60 Kalman estimates in debug replay

Status: Implemented and verified. Implementation commit: Pending.

Draw a red trajectory through Kalman box centers from the last 60 completed debug frames. Include predictions during loss, preserve gaps in estimates, and reset on target changes. Keep normal replay unchanged. Verify trajectory length, direction, and reset behavior.

All 18 tracker tests passed. A Car1 debug replay verified the 60-frame bound and reselection reset, and the drawing check verified that missing estimates break the line.
