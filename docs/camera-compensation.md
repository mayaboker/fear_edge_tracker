# How 2D camera compensation works

The tracker estimates camera motion from background points. It stores a **rigid 2D transform** in a 3 × 3 matrix with rotation and translation. A full projective homography can also model perspective changes. This implementation uses rotation and translation only, so it cannot fully compensate for zoom, perspective changes, or parallax.

## Step by step

1. **Prepare two frames.** The [camera worker](../src/fear_edge_tracker/camera.py) converts each selected frame to grayscale and downsizes it to at most 320 pixels wide. It masks the target box in both frames so the tracked car's own motion does not contribute to the camera estimate.
2. **Find background anchors.** OpenCV selects up to 80 trackable corners in the previous frame, outside the target mask. These anchors are reselected for each frame pair.
3. **Follow each anchor.** Lucas–Kanade optical flow finds the matching point in the current frame. The worker discards failed matches, points outside the image, and points inside the current target mask.
4. **Fit the motion.** RANSAC with `estimateAffinePartial2D` fits the matched points and marks the inliers. The fit needs at least 12 inliers and at least 50% of usable matches. The code removes scale from the fitted matrix, recomputes translation from the inlier centers, and converts translation back to source pixels.
5. **Accumulate the pose.** The worker left-multiplies the last pose by the newly fitted transform. If a fit fails or the gap exceeds 250 ms, it keeps the last successful pose and uses the current sample as the next matching reference. Reselecting the target or resetting the tracker resets the pose to identity.
6. **Apply the pose to Kalman.** On submission, [EdgeTracker](../src/fear_edge_tracker/edge.py) attaches the latest completed pose to the frame. An accepted FEAR or YOLO measurement uses the inverse of its own frame's pose to map the box center into stabilized coordinates. For publication and model search, the [Kalman geometry code](../src/fear_edge_tracker/motion.py) projects the predicted center back into image coordinates. It also rotates center velocity and position covariance. The box remains axis-aligned and its width and height are preserved by the pose transform.

## Car1 example · Frames 0 and 3

![Car1 frames 0 and 3 with matched background anchors, rejected matches, and the masked target box](images/camera-compensation/car1-background-anchors.jpg)

**Green** points were accepted by RANSAC. Matching numbers identify the same background point in both frames. **Red** points survived optical-flow filtering but were rejected by RANSAC. The **orange** box masks the target. This offline illustration uses the initial target box as the mask in both frames. In a live run the mask comes from the seed or the published estimate.

The pair is 100 ms apart at 30 FPS. The fit accepted **56 of 76** usable matches. It estimated about **1.37 px right**, **3.39 px down**, and **−0.064°** rotation in image coordinates. These are the transform parameters. The actual displacement of each point also depends on its location relative to the rotation origin.

## How the anchors give us the amount of motion

The estimator fits one rotation to the pattern of matched anchors. It uses **56 inlier pairs** in this example. After removing scale from the fit, it rotates the average of the old anchor positions, then measures the remaining offset to the average of the new positions.

```mermaid
flowchart LR
    P["Frame 0 average anchor position<br/>(753.929, 130.357)"]
    Q["Frame 3 average anchor position<br/>(755.446, 132.907)"]
    P -->|"Apply fitted rotation of −0.064°"| RP["Rotated frame 0 average<br/>(754.073, 129.520)"]
    RP -->|"Subtract from the frame 3 average"| T["Translation<br/>1.373 px right and 3.387 px down"]
    Q --> T
```

The resulting transform maps an old pixel position to a new one:

```text
new_position = rotation × old_position + translation

                [  1.0000   0.0011   1.3735 ]
transform   ≈   [ -0.0011   1.0000   3.3867 ]
                [  0        0        1      ]
```

The average anchor moved about **1.52 px right and 2.55 px down** between the two frames. The translation stored in the matrix is different because the rotation already accounts for part of that displacement. For a target measurement, Kalman applies the **inverse** of the attached pose to map its image position into stabilized coordinates.

## When a pose reaches the pipeline

When camera compensation is enabled, replay and debug estimate a pose for each retained frame before submitting it. Successful fits use that frame’s timestamp, so the published pose age is zero. On a failed fit the example holds the last accepted pose, retries against the last reference within the configured gap, then starts a new reference if the gap is exceeded. A new seed resets the pose to identity.

Library callers can continue using the background worker, which has one pending-frame slot and uses the configured rate limit. In that mode a submitted frame uses the latest completed pose, which can come from an earlier frame. Callers that compute their own poses can select prepared pose mode and supply the matrix, source frame ID, and timestamp on each submission. Neither path warps the full image. The camera controls are in [parameters.py](../src/fear_edge_tracker/parameters.py).

In JSON Lines logs, check `camera_compensation` on `pipeline_started`, `inliers` and `transform` on `camera_motion`, and `pose_frame` and `pose_age` on `result_published`. These fields show whether compensation was enabled, whether the estimator found a transform, and how old the pose was when Kalman used it.
