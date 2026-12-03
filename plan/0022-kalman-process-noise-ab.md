# Verify higher Kalman process noise

Status: Evaluated, existing default retained. Implementation commit: Pending.

Compare horizontal and vertical process acceleration variance of 6400 and 25600 on full Car1 and Car9 replays. Hold the seed, center measurement variance, initial velocity variance, and recovery settings fixed within each pair. Compare loss and steady-tracking jitter. Adopt the candidate if recovery improves without a material jitter regression.

| Clip | Center acceleration variance | Loss episodes | Lost frames | Center jitter p95 |
| --- | ---: | ---: | ---: | ---: |
| Car1 | 6400 | 5 | 67 | 1.629 px |
| Car1 | 25600 | 3 | 17 | 2.914 px |
| Car9 | 6400 | 2 | 10 | 1.403 px |
| Car9 | 25600 | 2 | 12 | 1.769 px |

Each run processed the full clip at its native capture timestamps and waited for inference per frame. Jitter is the magnitude of the second difference of the estimated centers over consecutive accepted tracking frames in streaks of at least ten frames. It includes real acceleration and is a proxy rather than ground-truth error. The higher value improved recovery on Car1 but worsened lost frames on Car9 and increased the jitter proxy on both. Keep the shared value at 6400. No ground-truth scores were computed because frame alignment has not been verified. All eleven tracker tests passed.
