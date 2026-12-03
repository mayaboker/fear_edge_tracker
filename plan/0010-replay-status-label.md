# Align the replay status label

Status: Implemented and verified. Implementation commit: 11c638efa0261056923d8ba15e764a697b913c24.

Share one status-line format between replay modes, with a padded source FPS field, a fixed-width reason field, and status at the end. Verify the text layout for both operating modes and run the tracker tests.

Verified that FPS decimal points and the trailing status separator align for 9.50 and 29.97 FPS. All eleven tracker tests passed after making gate-specific fixtures independent of replay defaults.
