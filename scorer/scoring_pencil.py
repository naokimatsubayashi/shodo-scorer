import cv2
import numpy as np

from .scoring import _apply_transform, load_comparison_images


WORKING_IMAGE_MAX_SIDE = 1600
BACKGROUND_WINDOW_RATIO = 0.04
BACKGROUND_MIN_WINDOW = 15
MIN_LINE_CONTRAST = 8
MIN_ALIGNED_LINE_VALUE = 64

# For writing 200 px across, the first five points are 1, 3, 5, 10 and 20 px.
# Distances between these points receive an interpolated score.
DISTANCE_SCORE_CURVE = (
    (0.005, 100.0),
    (0.015, 95.0),
    (0.025, 85.0),
    (0.050, 70.0),
    (0.100, 40.0),
    (0.150, 0.0),
)
COVERAGE_FULL_DISTANCE = 0.025
COVERAGE_ZERO_DISTANCE = 0.080

POSITION_WEIGHT = 0.60
MISSING_WEIGHT = 0.20
EXTRA_WEIGHT = 0.20


def _extract_lines(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    half_window = round(max(gray.shape) * BACKGROUND_WINDOW_RATIO / 2)
    window = max(BACKGROUND_MIN_WINDOW, 2 * half_window + 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        window,
        MIN_LINE_CONTRAST,
    )


def _compare_lines(source: np.ndarray, target: np.ndarray, writing_size: int) -> tuple[float, float]:
    distance_map = cv2.distanceTransform(1 - target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distances = distance_map[source != 0] / writing_size
    distance_limits, points = zip(*DISTANCE_SCORE_CURVE)
    proximity = np.interp(distances, distance_limits, points)
    coverage = np.interp(
        distances,
        (COVERAGE_FULL_DISTANCE, COVERAGE_ZERO_DISTANCE),
        (100.0, 0.0),
    )
    return float(proximity.mean()), float(coverage.mean())


def score_pencil(
    sample_path: str,
    submission_path: str,
    tx: float,
    ty: float,
    scale: float,
    rotate: float,
) -> tuple[float, dict]:
    """Score the aligned strokes using distances relative to the reference writing size."""
    sample, submission, (width_ratio, height_ratio) = load_comparison_images(
        sample_path,
        submission_path,
        max_side=WORKING_IMAGE_MAX_SIDE,
    )
    height, width = sample.shape[:2]

    sample_ink = (_extract_lines(sample) > 0).astype(np.uint8)
    # Extract ink before alignment so the padded edges of a photo cannot become strokes.
    submission_lines = _extract_lines(submission)
    if scale < 1.0:
        # Preserve thin strokes that would otherwise fall between pixels when shrinking.
        submission_lines = cv2.GaussianBlur(submission_lines, (3, 3), 0)
    aligned_ink = _apply_transform(
        submission_lines,
        width,
        height,
        tx * width_ratio,
        ty * height_ratio,
        scale,
        rotate,
        border_value=0,
    )
    submission_ink = (aligned_ink >= MIN_ALIGNED_LINE_VALUE).astype(np.uint8)

    _, _, writing_width, writing_height = cv2.boundingRect(sample_ink)
    writing_size = max(writing_width, writing_height)

    position_score = missing_score = extra_score = 0.0
    line_detection_error = None
    if not writing_size:
        line_detection_error = "sample"
    elif not submission_ink.any():
        line_detection_error = "submission"
    else:
        student_proximity, extra_score = _compare_lines(submission_ink, sample_ink, writing_size)
        sample_proximity, missing_score = _compare_lines(sample_ink, submission_ink, writing_size)
        position_score = (student_proximity + sample_proximity) / 2.0

    total_score = (
        position_score * POSITION_WEIGHT
        + missing_score * MISSING_WEIGHT
        + extra_score * EXTRA_WEIGHT
    )
    coverage_sum = missing_score + extra_score
    shape_score = 2 * missing_score * extra_score / coverage_sum if coverage_sum else 0.0

    return round(total_score, 1), {
        "position_score": round(position_score, 1),
        "missing_score": round(missing_score, 1),
        "extra_score": round(extra_score, 1),
        "shape_score": round(shape_score, 1),
        "precision": round(extra_score / 100.0, 4),
        "recall": round(missing_score / 100.0, 4),
        "weights": {
            "position": POSITION_WEIGHT,
            "missing": MISSING_WEIGHT,
            "extra": EXTRA_WEIGHT,
        },
        "reference_writing_size_px": writing_size,
        "line_detection_error": line_detection_error,
    }
