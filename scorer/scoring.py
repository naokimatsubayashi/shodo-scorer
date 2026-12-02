import numpy as np
import cv2


def _read_image(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def _to_binary(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_inv = 255 - bw  # 文字を白(255)に
    return bw_inv


def _apply_transform(img, out_w, out_h, tx, ty, scale, rotate_deg, *, border_value=(255, 255, 255)):
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2

    M = cv2.getRotationMatrix2D((cx, cy), rotate_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    aligned = cv2.warpAffine(
        img, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderValue=border_value
    )
    return aligned


def load_comparison_images(sample_path: str, submission_path: str, *, max_side: int | None = None):
    """Load both photos at the reference size and report any downscaling ratios."""
    sample = _read_image(sample_path)
    original_h, original_w = sample.shape[:2]
    out_h, out_w = original_h, original_w
    if max_side is not None and max(out_h, out_w) > max_side:
        ratio = max_side / max(out_h, out_w)
        out_w = max(1, round(out_w * ratio))
        out_h = max(1, round(out_h * ratio))
        sample = cv2.resize(sample, (out_w, out_h), interpolation=cv2.INTER_AREA)

    submission = _read_image(submission_path)

    submission_resized = cv2.resize(
        submission,
        (out_w, out_h),
        interpolation=cv2.INTER_AREA,
    )
    return sample, submission_resized, (out_w / original_w, out_h / original_h)


def prepare_aligned_images(
    sample_path: str,
    submission_path: str,
    tx: float,
    ty: float,
    scale: float,
    rotate: float,
):
    """Load both images and apply the existing manual alignment to the submission."""
    sample, submission_resized, _ = load_comparison_images(sample_path, submission_path)
    out_h, out_w = sample.shape[:2]
    aligned = _apply_transform(
        submission_resized,
        out_w,
        out_h,
        tx,
        ty,
        scale,
        rotate,
    )
    return sample, aligned


def score_overlap(sample_path: str, submission_path: str, tx: float, ty: float, scale: float, rotate: float):
    """
    小学生向けに「やさしめ採点」:
    1) 二値画像を少し膨張させて（dilate）ちょいズレOKにする
    2) 点数カーブを甘くする: score = 100*(f1**0.6)
    """
    sample, aligned = prepare_aligned_images(
        sample_path,
        submission_path,
        tx,
        ty,
        scale,
        rotate,
    )

    s_bw = _to_binary(sample)
    a_bw = _to_binary(aligned)

    # 文字=1
    s = (s_bw > 0).astype(np.uint8)
    a = (a_bw > 0).astype(np.uint8)

    # ✅ 許容を入れる（小さなズレ・線幅差を吸収）
    kernel = np.ones((3, 3), np.uint8)
    s2 = cv2.dilate(s, kernel, iterations=1)
    a2 = cv2.dilate(a, kernel, iterations=1)

    tp = int(np.sum((s2 == 1) & (a2 == 1)))
    fp = int(np.sum((s2 == 0) & (a2 == 1)))
    fn = int(np.sum((s2 == 1) & (a2 == 0)))

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    # ✅ カーブで甘くする（0.6は「結構やさしい」）
    adjusted = 100.0 * (f1 ** 0.6)

    score = float(round(adjusted, 1))
    detail = {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(round(precision, 4)),
        "recall": float(round(recall, 4)),
        "f1": float(round(f1, 4)),
        "score_adjusted": score,
        "note": "lenient: dilate(3x3,1) + score=100*(f1^0.6)"
    }
    return score, detail
