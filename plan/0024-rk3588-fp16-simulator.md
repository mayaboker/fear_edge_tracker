# RK3588 FP16 conversion and simulator replay

Status: Implemented and verified. Implementation commit: Pending.

Build and export the FEAR template, FEAR search, and VisDrone graphs for RK3588 FP16. Verify all three through the Toolkit2 host simulator and add a simulator inference backend for Debug Car1 with saved diagnostics. Preserve the physical-board backend. Smoke-test decoding and real replay through recovery.

Converted all three FP16 graphs and verified finite, shape-matched simulator outputs. Car1 debug GUI seeded and stepped through FEAR. In a separate forced-loss simulation, YOLO handed off on frame 3 and tracking resumed on frame 5. All thirteen tracker tests passed. Physical RK3588 and integer quantization remain unverified.
