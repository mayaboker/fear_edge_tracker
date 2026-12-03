# Trigger YOLO after the first low-confidence FEAR result

Status: Implemented and verified. Implementation commit: Pending.

Default to scheduling YOLO on the next eligible frame after one valid FEAR result scores below the tracker threshold. Keep invalid boxes and inference errors on their existing rejection path. Preserve the alternating recovery search, weak FEAR hints, and the confirmation requirement. Verify loss and YOLO scheduling in the debug path.

Twelve tests passed. The debug snapshot reports loss after the first low-score measurement and schedules a detector job. If that job misses, a second consistent weak box qualifies the wider fallback in the following detector job.
