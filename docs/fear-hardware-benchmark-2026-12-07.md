# FEAR benchmark on 7 December 2026

Local ONNX ran FEAR search at **7.16 ms median** and **8.42 ms p95** total latency on a workstation with an Intel Core i7-11700. The Radxa board at `10.0.0.58` was unreachable over SSH after two attempts. The comparison below uses the RKNN simulator on the same workstation. Physical RK3588 performance remains unmeasured.

## Workload

Both runs processed `data/car1.mp4` with frame-zero seed box `[623, 476, 69, 89]`, the same source model files, and the same 300 warm frames (indices 12–311). The benchmark used the seed box as the fixed search box on every frame.

## Warm latency

| Stage | Local ONNX median / p95 | Local RKNN simulator median / p95 |
|---|---:|---:|
| Preprocessing | 1.93 / 2.73 ms | 4.93 / 9.65 ms |
| Full inference | 5.09 / 6.01 ms | 81.70 / 95.51 ms |
| Native runtime call | 5.03 / 5.95 ms | 81.65 / 95.47 ms |
| Postprocessing | 0.08 / 0.13 ms | 0.12 / 0.15 ms |
| **Total** | **7.16 / 8.42 ms** | **86.92 / 103.35 ms** |

The simulator took **12.1× as long** at the median, with most of the gap inside the runtime call. The native runtime call is included in full inference.

## Run files

- [ONNX JSONL](../output/fear-hardware.ZWPikj/onnx.jsonl)
- [RKNN simulator JSONL](../output/fear-hardware.ZWPikj/rknn-sim.jsonl)
- [Seed JSON](../output/fear-hardware.ZWPikj/seed.json)
