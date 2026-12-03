# Confirm a YOLO seed in normal replay

Status: Implemented and verified. Implementation commit: e1a0c387f6c59dd5128f811c167b7590a58c3c34.

For normal replay without an explicit seed, run VisDrone on frame zero and show the highest-confidence detection for the chosen class. Hold the frame until Space confirms it. Allow manual ROI selection or quitting. Reuse the same decoded frame for tracker initialization and keep the replay asynchronous after confirmation. Preserve explicit seeds and Debug Car1. Verify the startup flow with the actual Car1 model.

All thirteen tests passed. The Car1 desktop smoke test held frame zero until Space, selected the class-3 YOLO box, and played frames 0, 1, and 2 in order without requiring a second confirmation.
