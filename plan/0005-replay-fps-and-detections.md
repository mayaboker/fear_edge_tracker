# Replay FPS and detector boxes

Status: Implemented and verified. Implementation commit: Pending.

Show source video FPS in the replay status annotation. Render every returned YOLO candidate on the searched frame using its recorded full-frame coordinates, label class and confidence, and distinguish the selected handoff from rejected detections. Keep crop outlines, the estimate on top, and existing playback behavior. Verify overlay drawing and run the tracker tests.

Seven tests passed. Verified the frame 141 overlay with its recorded handoff and an added class-mismatch candidate.
