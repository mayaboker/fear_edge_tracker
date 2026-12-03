# Keep normal replay playing through loss

Status: Implemented and verified. Implementation commit: Pending.

Show the latest completed FEAR box for the active selection in normal replay, label older inference with its source frame, and draw the Kalman estimate on top. Continue reading frames when tracking is lost so YOLO recovery can run. Preserve manual controls and debug auto-pause. Verify asynchronous box rendering and replay through loss.

Eleven tracker tests passed. Verified delayed FEAR box rendering and selection isolation. The Car1 desktop replay advanced through loss from frame 312 to 317 without a resume key.
