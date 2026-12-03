# Optional tracker IoU loss gate

Status: Implemented and verified. Implementation commit: 11c638efa0261056923d8ba15e764a697b913c24.

Add an enabled-by-default library parameter to disable IoU-triggered coasting and loss during tracking. Keep diagnostics and the existing confidence, motion, freshness, and recovery-confirmation checks. Verify a low-IoU, motion-consistent observation is accepted when the flag is off.

All ten tests passed, including acceptance of a low-IoU observation with the flag off and rejection of a subsequent motion-inconsistent observation.
