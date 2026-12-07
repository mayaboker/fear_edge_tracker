# Why one OpenBLAS thread is faster on this Radxa

With `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS` unset, the median Car1 frame took **18.324 ms**, down from **69.954 ms** with both variables unset. That is a **74% reduction** in median latency. Ground-truth mean IoU stayed at **0.880**, and all **199** scored frames reached IoU ≥ 0.50 in both runs.

## Radxa measurements

Each setting ran in a fresh Python process on the same RK3588 board, with the same RKNN FEAR models and Car1 frames 0–199. Frame 0 supplied the template. The table reports warm medians over frames 1–199. Total includes stabilization, Kalman prediction and correction, FEAR preprocessing, inference, and postprocessing. The OpenBLAS thread count was queried separately through the library loaded by NumPy.

```mermaid
xychart-beta
    title "Radxa median total latency"
    x-axis ["Unset", "OpenBLAS only", "OpenMP only", "Both"]
    y-axis "Latency (ms per frame)" 0 --> 75
    bar [69.954, 18.324, 18.316, 17.867]
```

| `OPENBLAS_NUM_THREADS` | `OMP_NUM_THREADS` | OpenBLAS threads | Kalman (ms) | FEAR inference (ms) | Total (ms) | Mean IoU |
|---|---|---:|---:|---:|---:|---:|
| Unset | Unset | 8 | 1.082 | 25.292 | 69.954 | 0.880 |
| 1 | Unset | 1 | 0.339 | 10.489 | 18.324 | 0.880 |
| Unset | 1 | 1 | 0.341 | 10.474 | 18.316 | 0.880 |
| 1 | 1 | 1 | 0.340 | 10.128 | 17.867 | 0.880 |

## What changed

The NumPy build on this board already loads OpenBLAS. Its runtime API reported the pthreads backend and eight configured threads with both limits unset. Either variable alone reduced the configured count to one on this installed build. That explains why this experiment did not show a separate benefit from setting both. Other OpenBLAS builds and versions can interpret the variables differently. [OpenBLAS runtime variables](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) · [OpenBLAS threading query](https://www.openmathlib.org/OpenBLAS/docs/extensions/)

Kalman prediction and correction use small matrices. The timing pattern is consistent with CPU threading overhead and contention affecting both Kalman and other stages. The FEAR inference timer measures elapsed time around the host runtime call and output validation. This test did not measure NPU execution time independently.

The table comes from one run per setting. The single-thread cases were close enough that their small ordering differences should not be treated as a ranking.

## Reproduce the comparison

From the Radxa checkout, with the project venv and RKNN models installed, run the [four-case example](../examples/radxa_openblas_benchmark.sh).

```sh
sh examples/radxa_openblas_benchmark.sh
```

To run the OpenBLAS-only case directly, unset any inherited OpenMP limit before starting Python.

```sh
env -u OMP_NUM_THREADS OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  .venv/bin/python scripts/benchmark_fear_radxa_kalman.py
```

Each case prints a summary to the terminal and creates no log file.
