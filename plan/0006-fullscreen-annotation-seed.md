# Fullscreen annotation-seeded replay

Status: Implemented and verified. Implementation commit: Pending.

Open debug replay fullscreen. Use the existing seed option to accept a comma-separated annotation file and use its first box on frame zero. Configure Debug Car1 with the checked-in Car1 annotation. Preserve JSON seeds and manual selection when a seed is omitted. Verify seed parsing and launch the debugger with the annotated target.

Verified the parsed frame-zero box, observed the launched window in fullscreen, and passed all seven tracker tests.
