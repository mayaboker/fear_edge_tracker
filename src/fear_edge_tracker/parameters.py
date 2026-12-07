"""Library configuration. Edit these settings before starting a replay or worker."""

# Tracking and worker lifecycle.
# Maximum measurement age in capture seconds before loss or a recovery confirmation is rejected.
FRESHNESS_SECONDS = .40

# Maximum age in capture seconds for a delayed inference result. Keep at least
# as large as FRESHNESS_SECONDS.
HISTORY_SECONDS = 1.

# Elapsed wall-clock seconds before an unfinished worker startup or inference job is marked
# stalled.
STALL_SECONDS = 10.

# Minimum FEAR confidence in [0, 1] for accepting a tracking measurement.
TRACKER_SCORE = .75

# Schedule YOLO on the next eligible frame after one valid below-threshold FEAR result.
# Set False to use MAX_REJECTIONS for low scores during normal tracking.
LOW_FEAR_SCORE_TRIGGERS_YOLO = True

# Maximum capture-time gap in seconds for estimating FEAR velocity and using its low-score crop anchor.
FEAR_SEARCH_MOTION_MAX_GAP_SECONDS = .25

# Minimum IoU between consecutive stabilized FEAR boxes before using their center displacement as velocity.
FEAR_SEARCH_MOTION_MIN_IOU = .20

# Minimum center error, in last accepted box diagonals, for an appearance-backed jump.
FEAR_JUMP_MIN_DISTANCE = .65

# Minimum drop in cosine similarity relative to the preceding accepted FEAR result for a jump.
FEAR_JUMP_MIN_APPEARANCE_DROP = .12

# Minimum overlap with the projected estimate for each FEAR recovery confirmation.
RECOVERY_CONFIRMATION_IOU = .25

# Number of consecutive rejected FEAR measurements that triggers loss.
MAX_REJECTIONS = 2

# Number of fresh accepted FEAR measurements required to resume tracking during recovery.
CONFIRMATIONS = 2

# Maximum time in seconds for each wait on the worker connection.
WORKER_POLL_SECONDS = .005

# Time in seconds to give the worker to exit normally before sending terminate.
WORKER_EXIT_GRACE_SECONDS = .15

# Time in seconds to wait after terminate before forcibly killing a worker that is still
# running.
WORKER_TERMINATE_GRACE_SECONDS = .50

# Recovery identity gates and crop geometry.
# Minimum cosine similarity in [-1, 1] to the trusted target template for appearance-verified
# recovery.
APPEARANCE_THRESHOLD = .40

# Minimum cosine-similarity lead over the runner-up when multiple detections pass the appearance
# gate.
APPEARANCE_GAP = .10

# Minimum YOLO confidence in [0, 1] for the fallback when no candidate passes appearance and
# exactly one passes the motion gate.
CONFIDENCE_FALLBACK_SCORE = .70

# Minimum YOLO confidence for the sole motion-consistent candidate in a close appearance tie.
RECOVERY_MOTION_TIEBREAK_SCORE = .70

# Minimum width and height relative to the last trusted box when a detection fails the motion gate.
RECOVERY_OFF_MOTION_MIN_DIMENSION_RATIO = .60

# Maximum width or height ratio relative to the reference box. Each dimension must also be at
# least its reciprocal.
RECOVERY_MAX_SIZE_RATIO = 4.

# Minimum candidate area as a fraction of the frozen reference box area.
RECOVERY_MIN_AREA_RATIO = .15

# Maximum fraction of the frame width or height for the base recovery crop before scaling.
RECOVERY_FRAME_FRACTION = .35

# Minimum FEAR confidence for a rejected box to serve as search evidence below TRACKER_SCORE.
RECOVERY_WEAK_HINT_SCORE = .75

# Minimum cosine similarity to the trusted template for each low-confidence hint observation.
RECOVERY_WEAK_HINT_APPEARANCE = .75

# Minimum overlap between the two rejected FEAR boxes in stabilized coordinates.
RECOVERY_WEAK_HINT_IOU = .45

# Maximum age in capture seconds for a weak hint and maximum gap between its observations.
RECOVERY_WEAK_HINT_SECONDS = .25

# Width and height multiplier for the YOLO crop around a qualified low-confidence FEAR hint.
RECOVERY_WEAK_HINT_SCALE = 3.

# Number of position standard deviations to pad on each side of the primary crop, subject to its
# frame cap.
RECOVERY_SIGMA_MARGIN = 3.

# Time in seconds multiplied by target speed to budget extra crop space along its direction of
# travel.
RECOVERY_LOOKAHEAD_SECONDS = .25

# Maximum extra directional padding as a multiple of the predicted box dimension on each axis.
RECOVERY_MAX_LEAD_SCALE = 2.

# Minimum primary crop dimension as a multiple of the reference box dimension, subject to
# clipping and the frame cap.
RECOVERY_MIN_CROP_SCALE = 4.

# Minimum crop size relative to the reference box on the one retry for a clipped candidate.
RECOVERY_RETRY_CROP_SCALE = 5.

# Distance in source pixels from a search-crop edge that counts as touching it.
RECOVERY_EDGE_TOLERANCE_PX = 1.

# A touching candidate below this fraction of reference width or height is rejected as partial.
RECOVERY_EDGE_MIN_DIMENSION_RATIO = .60

# Fraction of extra directional crop space placed behind the target. The remainder goes ahead.
RECOVERY_TRAILING_FRACTION = .30

# Kalman noise and YOLO motion consistency.
# Maximum squared Mahalanobis distance for the motion-checked YOLO confidence fallback.
MOTION_GATE = 13.28

# Process-noise variances for horizontal, vertical, and area acceleration. The area term scales
# with the seed area squared.
PROCESS_ACCELERATION_VARIANCE = (6400., 6400., 2.)

# Measurement-noise variances in center-x, center-y, area, and aspect-ratio order. The last two
# scale with the squared seed values.
MEASUREMENT_VARIANCE = (4., 4., .08, .08)

# Initial variances for horizontal, vertical, and area velocity. The area term scales with the
# seed area squared.
INITIAL_VELOCITY_VARIANCE = (2500., 2500., 2.)

# Background camera motion compensation.
# Enable background camera motion estimation and stabilized tracking by default.
CAMERA_COMPENSATION = True

# Maximum number of camera motion samples processed per capture second.
CAMERA_MAX_RATE_HZ = 15

# Largest capture-time gap allowed between frames used to fit camera motion.
CAMERA_MAX_GAP_SECONDS = .250

# Maximum image width in pixels after downsampling for camera motion estimation.
CAMERA_MAX_WIDTH = 320

# Maximum number of background feature points selected per motion sample.
CAMERA_MAX_FEATURES = 80

# Minimum corner quality as a fraction of the strongest corner response.
CAMERA_FEATURE_QUALITY = .01

# Minimum separation in downsampled pixels between selected feature points.
CAMERA_FEATURE_SPACING = 5

# Minimum number of matching points required to accept a camera motion fit.
CAMERA_MIN_INLIERS = 12

# Minimum fraction of eligible matched points that must support the camera motion fit.
CAMERA_MIN_INLIER_FRACTION = .50

# Runtime inference settings.
# Inference backend default. Choose "onnx" for CPU, "rknn-sim" for host simulation, or
# "rknn" for a compatible board runtime.
DEFAULT_ENGINE = "onnx"

# Enable per-frame FEAR tracking stage durations in nanoseconds in structured replay telemetry.
FEAR_TRACK_TIMING = False

# Number of search frames discarded after the first cold search in the headless benchmark.
FEAR_BENCHMARK_WARMUP_FRAMES = 10

# Maximum number of warm search frames measured in the headless benchmark.
FEAR_BENCHMARK_MAX_FRAMES = 300

# Number of consecutive stored Car1 frames measured by the Radxa summary, including frame zero.
FEAR_RADXA_BENCHMARK_FRAMES = 200

# Minimum IoU counted as a successful localization in the Radxa summary, in [0, 1].
FEAR_RADXA_BENCHMARK_SUCCESS_IOU = 0.50

# Allow the host simulator to compile its three RK3588 graphs before the worker is ready.
RKNN_SIM_STARTUP_SECONDS = 60.

# Target chip used for both exported graphs and the host simulation build.
RKNN_TARGET_PLATFORM = "rk3588"

# Floating-point precision used by the RKNN build when integer quantization is disabled.
RKNN_FLOAT_DTYPE = "float16"

# Number of CPU threads available to an ONNX Runtime session for parallel work within an
# operation.
ONNX_THREADS = 2

# Minimum YOLO class confidence in [0, 1] for retaining a raw prediction before non-maximum
# suppression.
DETECTOR_CONFIDENCE = .25

# IoU threshold above which overlapping same-class YOLO boxes are suppressed in favor of the
# higher-score box.
NMS_IOU = .45

# Model contracts. These values must match the exported graphs.
# Model artifact basenames in load order. The selected backend supplies the file extension.
GRAPHS = ("fear_template", "fear_search", "visdrone")

# Square FEAR template input side length in pixels.
TEMPLATE_SIZE = 128

# Square FEAR search input side length in pixels.
SEARCH_SIZE = 256

# Extra crop margin on each side of the template box as a fraction of its width or height.
TEMPLATE_CONTEXT = .2

# Extra crop margin on each side of the predicted box as a fraction of its width or height.
SEARCH_CONTEXT = 2.

# Distance in search-image pixels between adjacent FEAR score-map cells.
FEAR_STRIDE = 16

# Number of rows and columns in the FEAR classification and regression grids.
FEAR_SCORE_SIZE = 16

# Minimum decoded FEAR width or height in source-frame pixels before clipping.
FEAR_MIN_BOX_SIZE = 3

# Per-channel RGB mean subtracted after scaling FEAR input pixels to [0, 1].
FEAR_RGB_MEAN = (.485, .456, .406)

# Per-channel RGB standard deviation used to divide the mean-centered FEAR input.
FEAR_RGB_STD = (.229, .224, .225)

# VisDrone letterbox input width in pixels.
DETECTOR_WIDTH = 640

# VisDrone letterbox input height in pixels.
DETECTOR_HEIGHT = 384

# Number of VisDrone classes. Valid class IDs start at zero.
DETECTOR_CLASS_COUNT = 10

# Required raw VisDrone output dimensions in batch, box-and-class channels, and anchor-point
# order.
DETECTOR_OUTPUT_SHAPE = (1, 14, 5040)

# Byte value used for each RGB channel in the detector letterbox padding.
DETECTOR_PADDING = 114

# Source frames per submitted replay frame. Use 1, 2, 3, or 4 for full, half, third, or quarter rate.
# Both replay modes preserve source timestamps and multiply YOLO recovery crop dimensions by this stride.
REPLAY_FRAME_STRIDE = 1

# Number of recent publications used to measure overall and Kalman output FPS. Use at least two.
OUTPUT_FPS_SAMPLE_COUNT = 16

# Diagnostics buffering.
# Maximum number of diagnostic records buffered before new records are dropped.
LOG_QUEUE_CAPACITY = 1024

# Maximum time in seconds the log writer waits for an entry before rechecking shutdown.
LOG_POLL_SECONDS = .05
