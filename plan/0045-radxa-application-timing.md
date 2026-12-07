# Radxa application timing

## Goal
Explain full-application tracking latency using correlated FEAR search, template refresh, and worker round-trip measurements.

## Implementation
Add an optional template refresh duration beside existing per-frame FEAR stage timings. Join the timing records to the existing whole-job event by run and job ID. Run the full tracking pipeline on Car1 at source cadence on the Radxa.

## Interfaces and defaults
Use the existing FEAR_TRACK_TIMING parameter. Keep the measurement schema additive and represent skipped template refreshes with null. Leave runtime and tracking defaults in place.

## Verification
Exercise timing with and without a template refresh and check the measured board run for complete matching records and timing arithmetic.

## Status
Complete. Implementation commit Pending.

All 23 unit tests passed. A focused worker check confirmed that template refresh
is timed when it runs and logged as null when skipped. The Radxa completed the
normal Car1 replay loop at its configured pacing with display calls stubbed
and camera compensation enabled. All 546 completed track jobs matched their
whole-job records. Median search, refresh, and whole-job latency were 35.98,
12.23, and 51.28 ms. The slowest track job was 86.56 ms, including 52.20 ms in
template refresh. Logs and joined statistics are in
`output/radxa-app-timing.VKs01I/`.
