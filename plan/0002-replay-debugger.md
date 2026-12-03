# Frame-exact replay debugger

Status: Implemented and verified. Implementation commit: 4ba609d04c96cb5887c01df2573f5bc27fd759d4.

Add optional `--debug` and a separate Debug Car1 task. Serialize frame processing, stop on the loss frame before recovery, step exactly once or resume, and rearm after tracking recovers. Use frame-specific committed diagnostics and preview the next operation on the paused image. Draw FEAR orange, the estimate red, the YOLO crop magenta, rejected target-class detections gray, and the accepted handoff cyan. Report failure reasons and gate values in the terminal and trace. Preserve the asynchronous replay default.

Verify exact loss and freshness boundaries, recovery and overlay alignment, and a Car1 smoke run.

Seven tracker tests passed. The Car1 OpenCV smoke test paused on frame 80 with a prediction IoU of 0.391 against the 0.50 threshold, previewed YOLO, and processed exactly frame 81 on a single step.
