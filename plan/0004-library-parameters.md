# Centralize library parameters

Status: Implemented and verified. Implementation commit: 286218ddfe0f9df0dab4b28dfa5ac1280d543bef.

Move pipeline defaults, recovery gates, Kalman tuning, camera motion settings, model contracts, and worker and log timing into `fear_edge_tracker.parameters`. Keep existing values, caller overrides, and CLI options. The example and both inference backends use the shared library configuration. Verify import, existing tests, CLI compatibility, and a recorded handoff.

Seven tests passed. CLI help exposed the existing options, and the Car1 replay still re-anchored on frame 81 and tracked on frame 83.
