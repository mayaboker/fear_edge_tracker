# Set thread limits for Radxa replay

## Goal
Apply the measured one-thread settings when launching the existing Radxa replay task from VS Code.

## Implementation
Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 on the remote Python command. Document the task defaults.

## Interfaces and defaults
The task name and arguments stay the same. The thread settings apply to the task process and its workers.

## Verification
Parse the task and execute its remote shell command against a mock Python executable to verify the environment and replay arguments.

## Status
Implemented and verified. Implementation commit Pending.

The task JSON and shell syntax passed validation. A mock Python executable
received both variables set to 1 and the existing RKNN replay arguments.
