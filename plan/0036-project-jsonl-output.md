# Project JSONL output

- Goal: save VS Code task-generated JSONL logs under the project's output directory.
- Steps: update local and Radxa task paths, ignore generated output, and document the location.
- Interfaces and defaults: preserve unique per-run directories, explicit --log paths, and plain replay behavior. Radxa writes under its remote checkout.
- Verification: validated JSON and shell syntax, unique paths for all four logging tasks, and Git ignore behavior. Replay and SSH were not launched.
- Status: Implemented and verified.
- Implementation commit: Pending.
