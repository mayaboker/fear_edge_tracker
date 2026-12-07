# FEAR INT8 conversion

- Goal: export and evaluate FEAR template and search INT8 graphs on RK3588 Toolkit2 simulator.
- Steps: collect Car1 calibration pairs, build both graphs, compare held-out model outputs and timing against FP16, and document the results.
- Interface: opt-in convert-fear-int8 command. Preserve FP16, YOLO, and runtime defaults.
- Defaults: frames 0–299 for calibration and frames 300 onward for evaluation. Local simulator only.
- Verification: both W8A8 models exported and evaluated against FP16 on 100 held-out pairs. Embedded INT8 I/O metadata verified. All 20 unit tests passed.
- Status: Implemented and verified.
- Implementation commit: Pending.
