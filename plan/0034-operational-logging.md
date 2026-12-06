# Operational logging

- Goal: route library runtime messages through host-configured Loguru independently of JSONL.
- Implementation: add lifecycle, loss, watchdog, worker failure, and camera events. Configure one demo stderr sink with namespace filtering. Promote Loguru to a runtime dependency.
- Interfaces and defaults: existing tracker and CLI APIs. Demo INFO and library INFO by default, configurable in the demo dictionary.
- Verification: all 20 unit tests passed. Targeted checks passed for WARNING, INFO, and DEBUG filtering, startup failure, camera warning suppression and reset, and JSONL output. The offline lockfile check passed.
- Status: Implemented and verified.
- Implementation commit: Pending.
