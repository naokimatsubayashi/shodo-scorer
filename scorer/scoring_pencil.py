import cv2
import numpy as np

from .pencil_characters import compare_character_lines, extract_character_lines
from .scoring import load_comparison_images


WORKING_IMAGE_MAX_SIDE = 1600
BACKGROUND_WINDOW_RATIO = 0.04
BACKGROUND_MIN_WINDOW = 15
MIN_LINE_CONTRAST = 8

# Initial score curve, to be adjusted using more teacher-scored examples.
# The input is a character-shape similarity between 0 and 1.
SCORE_CURVE = (
    (0.00, 0.0),
    (0.35, 25.0),
    (0.55, 45.0),
    (0.70, 70.0),
    (0.78, 80.0),
    (0.85, 90.0),
    (0.93, 97.0),
    (0.99, 99.6),
    (1.00, 100.0),
)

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


def _calibrate(similarity: float) -> float:
    similarities, scores = zip(*SCORE_CURVE)
    return float(np.interp(np.clip(similarity, 0.0, 1.0), similarities, scores))


def score_pencil(
    sample_path: str,
    submission_path: str,
    tx: float,
    ty: float,
    scale: float,
    rotate: float,
) -> tuple[float, dict]:
    """Compare individual character shapes, allowing each one to be repositioned."""
    sample, submission, _ = load_comparison_images(
        sample_path,
        submission_path,
        max_side=WORKING_IMAGE_MAX_SIDE,
    )

    # Character crops are positioned and scaled independently. This makes the
    # score insensitive to a whole-photo shift or to a character's position
    # along a line. Ruled paper is deskewed using its guides when available.
    sample_ink = _extract_lines(sample)
    submission_ink = _extract_lines(submission)
    sample_lines, transpose = extract_character_lines(sample_ink)
    submission_lines, _ = extract_character_lines(submission_ink, transpose=transpose, rotate=rotate)

    sample_points = cv2.findNonZero(sample_ink)
    if sample_points is None:
        writing_size = 0
    else:
        _, _, width, height = cv2.boundingRect(sample_points)
        writing_size = max(width, height)

    error = None
    if not sample_lines:
        error = "sample"
    elif not submission_lines:
        error = "submission"

    weights = {
        "position": POSITION_WEIGHT,
        "missing": MISSING_WEIGHT,
        "extra": EXTRA_WEIGHT,
    }
    if error:
        return 0.0, {
            "position_score": 0.0,
            "missing_score": 0.0,
            "extra_score": 0.0,
            "shape_score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "weights": weights,
            "reference_writing_size_px": writing_size,
            "line_detection_error": error,
        }

    comparison = compare_character_lines(sample_lines, submission_lines)
    sample_count = comparison["sample_count"]
    submission_count = comparison["submission_count"]
    position_similarity = comparison["total"] / max(sample_count, submission_count)
    missing_similarity = comparison["total_recall"] / sample_count
    extra_similarity = comparison["total_precision"] / submission_count

    position_score = _calibrate(position_similarity)
    missing_score = _calibrate(missing_similarity)
    extra_score = _calibrate(extra_similarity)
    total = (
        position_score * POSITION_WEIGHT
        + missing_score * MISSING_WEIGHT
        + extra_score * EXTRA_WEIGHT
    )

    characters = [
        {
            "line": character["line"],
            "index": character["index"],
            "score": round(_calibrate(character["similarity"]), 1),
        }
        for character in comparison["characters"]
    ]
    return round(total, 1), {
        "method": "character_shapes",
        "position_score": round(position_score, 1),
        "missing_score": round(missing_score, 1),
        "extra_score": round(extra_score, 1),
        "shape_score": round(position_score, 1),
        "precision": round(extra_similarity, 4),
        "recall": round(missing_similarity, 4),
        "weights": weights,
        "reference_writing_size_px": writing_size,
        "reference_character_count": sample_count,
        "submission_character_count": submission_count,
        "matched_character_count": comparison["matched_count"],
        "characters": characters,
        "line_detection_error": None,
    }
