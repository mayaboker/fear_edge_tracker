# Migrate the pipeline data flow

Status: Implemented. Hardware verification pending. Implementation commit: Pending.

Separate frame ingress, pending inference, job planning, and measurement commit internally. Keep the existing public API, replay and debug behavior, and FEAR loss and recovery rules. Share job planning with debug previews and consume recovery state only on dispatch. Preserve source timestamps and attached poses through delayed measurement commits.

Verify pending replacement, seed priority, preview and dispatch consistency, and delayed updates. Compare fixed-seed Car1 decisions and smoke-test replay.

All 19 tests passed, including repeated preview and source pose checks. Fixed-seed CPU debug comparison matched all 375 frames for statuses, decisions, and recovery crops. CPU replay submitted 60 frames at 30 FPS. Radxa verification could not run because SSH to 10.0.0.58 reported no route to host.
