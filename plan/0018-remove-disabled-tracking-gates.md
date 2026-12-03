# Remove disabled tracking gates

Status: Implemented and verified. Implementation commit: 9229d9b8b68993ae0c4788b3233264c2f2988d4b.

Remove the disabled normal-tracking IoU and FEAR motion gates, their parameters, and the obsolete motion-rejection hint crop. Keep diagnostic distances, recovery overlap, YOLO's motion-checked confidence fallback, FEAR search hints, and the existing low-score and freshness behavior. Verify tests, check for retired parameter references, and compare replay decisions before and after cleanup.

All eleven tests passed. Car1 before and after cleanup had identical frame 300–409 transition points and counts, and the same 4.96 px mean post-update gap for the accepted measurements on frames 310–342. All remaining parameters are referenced.
