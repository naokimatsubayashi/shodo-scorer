"""Detect and compare individual characters in a pencil-writing photograph."""

import cv2
import numpy as np


CHARACTER_SIZE = 64
CHARACTER_CONTENT_SIZE = 56
CHARACTER_DISTANCE_FALLOFF = 4.0
CHARACTER_ALIGNMENT_RADIUS = 16


def _runs(values):
    changes = np.flatnonzero(np.diff(np.pad(values.astype(np.int8), (1, 1))))
    return [(int(start), int(end)) for start, end in zip(changes[::2], changes[1::2])]


def _deskew(mask):
    height, width = mask.shape
    longest_side = max(height, width)
    if longest_side < 600:
        return mask, False

    interior = mask.copy()
    interior[:round(height * 0.16), :] = 0
    interior[round(height * 0.84):, :] = 0
    interior[:, :round(width * 0.06)] = 0
    interior[:, round(width * 0.94):] = 0
    candidates = cv2.HoughLinesP(
        interior,
        1,
        np.pi / 1440,
        threshold=round(longest_side * 0.06),
        minLineLength=round(longest_side * 0.22),
        maxLineGap=round(longest_side * 0.012),
    )
    if candidates is None:
        return mask, False

    angles = []
    horizontal_positions = set()
    vertical_positions = set()
    position_step = max(1, min(height, width) * 0.025)
    for x1, y1, x2, y2 in candidates[:, 0, :]:
        dx = int(x2) - int(x1)
        dy = int(y2) - int(y1)
        angle = float(np.degrees(np.arctan2(dy, dx)))
        while angle > 45:
            angle -= 90
        while angle < -45:
            angle += 90
        if abs(angle) > 35:
            continue
        if abs(dx) >= abs(dy) and dx:
            position = y1 + dy * (width / 2 - x1) / dx
            horizontal_positions.add(round(position / position_step))
        elif dy:
            position = x1 + dx * (height / 2 - y1) / dy
            vertical_positions.add(round(position / position_step))
        angles.append(angle)

    if len(horizontal_positions) < 3 and len(vertical_positions) < 3:
        return mask, False
    angle = float(np.median(angles))
    if abs(angle) < 1.0:
        return mask, True
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        mask, transform, (width, height), flags=cv2.INTER_LINEAR, borderValue=0,
    ), True


def _remove_paper_lines(mask):
    height, width = mask.shape
    longest_side = max(height, width)
    if longest_side < 600:
        return mask

    candidates = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 720,
        threshold=round(longest_side * 0.065),
        minLineLength=round(longest_side * 0.16),
        maxLineGap=round(longest_side * 0.01),
    )
    if candidates is None:
        return mask

    horizontal = []
    vertical = []
    for x1, y1, x2, y2 in candidates[:, 0, :]:
        dx = abs(int(x2) - int(x1))
        dy = abs(int(y2) - int(y1))
        if dx and dy <= dx * 0.05:
            horizontal.append((x1, y1, x2, y2))
        elif dy and dx <= dy * 0.05:
            vertical.append((x1, y1, x2, y2))

    def distinct_positions(lines, horizontal_direction):
        positions = sorted(
            ((y1 + y2) / 2 if horizontal_direction else (x1 + x2) / 2)
            for x1, y1, x2, y2 in lines
        )
        groups = []
        for position in positions:
            if not groups or position - groups[-1] > longest_side * 0.012:
                groups.append(position)
        return len(groups)

    # Repeated detections of a single long stroke are not a paper grid.
    if distinct_positions(horizontal, True) < 2 or distinct_positions(vertical, False) < 2:
        return mask

    rules = np.zeros_like(mask)
    for x1, y1, x2, y2 in horizontal + vertical:
        cv2.line(rules, (x1, y1), (x2, y2), 255, max(2, round(longest_side * 0.002)))
    return cv2.bitwise_and(mask, cv2.bitwise_not(rules))


def _remove_noise(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    selected = np.ones(count, dtype=np.uint8)
    selected[0] = 0

    # On larger photographs, the frame and dark background can form large
    # connected areas. Keep small-image drawings intact.
    size_limit = max(mask.shape) * 0.115
    for index in range(1, count):
        _, _, width, height, area = stats[index]
        if area < 5:
            selected[index] = 0
        elif max(mask.shape) >= 600 and count > 15:
            if width >= size_limit or height >= size_limit:
                selected[index] = 0
            elif (width > 80 and height < 5) or (height > 80 and width < 5):
                selected[index] = 0
    return selected[labels] * 255


def _characters_in_line(mask):
    height, width = mask.shape
    projection = np.count_nonzero(mask, axis=0)
    active = (projection >= max(1, round(height * 0.025))).astype(np.uint8)[None, :]
    bridge = max(3, round(height * 0.11))
    active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8))[0]

    parts = []
    for start, end in _runs(active):
        ink = int(projection[start:end].sum())
        if end - start <= 2 or ink < max(25, height * height * 0.01):
            continue
        if end - start < height * 0.12 and (start < width * 0.05 or start > width * 0.95):
            continue
        parts.append((start, end))

    if parts:
        start, end = parts[-1]
        points = cv2.findNonZero(mask[:, start:end])
        if points is not None:
            _, _, part_width, part_height = cv2.boundingRect(points)
            if part_width < height * 0.35 and part_height < height * 0.35:
                parts.pop()

    # A separated diacritic or a component of a character should remain in
    # the same box. Keep a small kana followed by a full character separate.
    combined = []
    for start, end in parts:
        if combined:
            previous_start, previous_end = combined[-1]
            previous_width = previous_end - previous_start
            current_width = end - start
            close = start - previous_end < height * 0.30
            fits_character = end - previous_start < height * 1.30
            small_parts = (
                current_width < height * 0.35
                or (previous_width < height * 0.45 and current_width < height * 0.55)
            )
            if close and fits_character and small_parts:
                combined[-1] = (previous_start, end)
                continue
        combined.append((start, end))

    boxes = []
    for start, end in combined:
        if end - start > height * 1.5:
            ink = projection[start:end]
            left = round(len(ink) * 0.35)
            right = round(len(ink) * 0.65)
            smoothed = np.convolve(ink, np.ones(7) / 7, mode="same")
            if right > left:
                boundary = start + left + int(np.argmin(smoothed[left:right]))
                boxes.extend(((start, boundary), (boundary, end)))
                continue
        boxes.append((start, end))

    characters = []
    for index, (start, end) in enumerate(boxes):
        image = mask[:, start:end]
        points = cv2.findNonZero(image)
        if points is None:
            continue
        x, y, character_width, character_height = cv2.boundingRect(points)
        # Small punctuation at the edge of a line is omitted from matching
        # so it cannot shift the subsequent character correspondence.
        if (index in (0, len(boxes) - 1)
                and character_width < height * 0.35
                and character_height < height * 0.35):
            continue
        if end > width * 0.90 and character_height < height * 0.20:
            continue
        characters.append(image[y:y + character_height, x:x + character_width])
    return characters


def _lines_for_axis(mask):
    height, width = mask.shape
    smoothing = max(3, round(min(height, width) * 0.0175) | 1)
    projection = np.count_nonzero(mask, axis=1)
    smoothed = np.convolve(projection, np.ones(smoothing) / smoothing, mode="same")
    minimum_ink = max(1, width * 0.006)
    minimum_height = max(3, min(height, width) * 0.025)
    maximum_height = min(height, width) * 0.50

    candidates = []
    for start, end in _runs(smoothed > minimum_ink):
        if not minimum_height <= end - start <= maximum_height:
            continue
        characters = _characters_in_line(mask[start:end, :])
        if len(characters) >= 2:
            character_height = float(np.median([character.shape[0] for character in characters]))
            if character_height >= (end - start) * 0.50:
                candidates.append((character_height, characters))

    if not candidates:
        return []

    typical_height = float(np.median([height for height, _ in candidates]))
    candidates = [
        item for item in candidates if typical_height * 0.55 <= item[0] <= typical_height * 1.6
    ]
    if not candidates:
        return []
    minimum_count = max(2, round(max(len(characters) for _, characters in candidates) * 0.5))
    return [characters for _, characters in candidates if len(characters) >= minimum_count]


def _one_character(mask):
    points = cv2.findNonZero(mask)
    if points is None:
        return []
    x, y, width, height = cv2.boundingRect(points)
    count, _, _, _ = cv2.connectedComponentsWithStats(mask, 8)
    if max(width, height) > max(mask.shape) * 0.75 and count > 20:
        return []
    if max(width, height) > 2.5 * max(1, min(width, height)):
        if count > 5:
            return []
    return [[mask[y:y + height, x:x + width]]]


def extract_character_lines(mask, *, transpose=None, rotate=0.0):
    original_components, _, _, _ = cv2.connectedComponentsWithStats(mask, 8)
    if original_components == 2:
        if rotate:
            height, width = mask.shape
            transform = cv2.getRotationMatrix2D((width / 2, height / 2), rotate, 1.0)
            mask = cv2.warpAffine(
                mask, transform, (width, height), flags=cv2.INTER_LINEAR, borderValue=0,
            )
        if transpose:
            mask = mask.T
        return _one_character(mask), bool(transpose)

    mask, has_guides = _deskew(mask)
    if not has_guides and rotate:
        height, width = mask.shape
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), rotate, 1.0)
        mask = cv2.warpAffine(
            mask, transform, (width, height), flags=cv2.INTER_LINEAR, borderValue=0,
        )
    mask = _remove_noise(_remove_paper_lines(mask))
    component_count, _, _, _ = cv2.connectedComponentsWithStats(mask, 8)
    if component_count == 2:
        if transpose:
            mask = mask.T
        return _one_character(mask), bool(transpose)
    if transpose is None:
        horizontal = _lines_for_axis(mask)
        vertical = _lines_for_axis(mask.T)
        horizontal_size = max((len(line) for line in horizontal), default=0)
        vertical_size = max((len(line) for line in vertical), default=0)
        transpose = vertical_size > horizontal_size
        lines = vertical if transpose else horizontal
        if transpose:
            mask = mask.T
    else:
        if transpose:
            mask = mask.T
        lines = _lines_for_axis(mask)
    if not lines:
        lines = _one_character(mask)
    return lines, transpose


def _normalize_character(image):
    height, width = image.shape
    largest_side = max(width, height)
    if not largest_side:
        return np.zeros((CHARACTER_SIZE, CHARACTER_SIZE), dtype=np.uint8)

    scaled_width = max(1, round(width * CHARACTER_CONTENT_SIZE / largest_side))
    scaled_height = max(1, round(height * CHARACTER_CONTENT_SIZE / largest_side))
    resized = cv2.resize(image, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CHARACTER_SIZE, CHARACTER_SIZE), dtype=np.uint8)
    top = (CHARACTER_SIZE - scaled_height) // 2
    left = (CHARACTER_SIZE - scaled_width) // 2
    canvas[top:top + scaled_height, left:left + scaled_width] = resized > 50
    return canvas


def _character_scores(sample, submission):
    sample = _normalize_character(sample)
    submission = _normalize_character(submission)
    if not sample.any() or not submission.any():
        return 0.0, 0.0, 0.0

    to_sample = cv2.distanceTransform(1 - sample, cv2.DIST_L2, 3)
    to_submission = cv2.distanceTransform(1 - submission, cv2.DIST_L2, 3)
    sample_nearness = np.exp(-to_sample / CHARACTER_DISTANCE_FALLOFF).astype(np.float32)
    submission_nearness = np.exp(-to_submission / CHARACTER_DISTANCE_FALLOFF).astype(np.float32)
    radius = CHARACTER_ALIGNMENT_RADIUS
    sample_nearness = np.pad(sample_nearness, radius)
    submission_nearness = np.pad(submission_nearness, radius)
    precision_grid = cv2.matchTemplate(
        sample_nearness, submission.astype(np.float32), cv2.TM_CCORR,
    ) / np.count_nonzero(submission)
    recall_grid = cv2.matchTemplate(
        submission_nearness, sample.astype(np.float32), cv2.TM_CCORR,
    )[::-1, ::-1] / np.count_nonzero(sample)
    y, x = np.unravel_index(np.argmax(precision_grid + recall_grid), precision_grid.shape)
    precision = float(np.clip(precision_grid[y, x], 0.0, 1.0))
    recall = float(np.clip(recall_grid[y, x], 0.0, 1.0))
    return (precision + recall) / 2.0, precision, recall


def _character_similarity(sample, submission):
    return _character_scores(sample, submission)[0]


def _match_sequence(sample, submission, similarity):
    sample_count = len(sample)
    submission_count = len(submission)
    values = np.zeros((sample_count + 1, submission_count + 1), dtype=np.float32)
    directions = np.zeros((sample_count + 1, submission_count + 1), dtype=np.uint8)
    similarities = np.zeros((sample_count, submission_count), dtype=np.float32)

    for i, sample_item in enumerate(sample, 1):
        for j, submission_item in enumerate(submission, 1):
            similarities[i - 1, j - 1] = similarity(sample_item, submission_item)
            options = (
                values[i - 1, j - 1] + similarities[i - 1, j - 1],
                values[i - 1, j],
                values[i, j - 1],
            )
            direction = int(np.argmax(options))
            values[i, j] = options[direction]
            directions[i, j] = direction

    matches = []
    i, j = sample_count, submission_count
    while i and j:
        direction = directions[i, j]
        if direction == 0:
            matches.append((i - 1, j - 1, float(similarities[i - 1, j - 1])))
            i -= 1
            j -= 1
        elif direction == 1:
            i -= 1
        else:
            j -= 1
    return matches[::-1]


def compare_character_lines(sample_lines, submission_lines):
    def line_similarity(sample, submission):
        return sum(score for _, _, score in _match_sequence(sample, submission, _character_similarity))

    line_matches = _match_sequence(sample_lines, submission_lines, line_similarity)
    total = 0.0
    total_precision = 0.0
    total_recall = 0.0
    character_results = []
    matched_count = 0
    for sample_line, submission_line, _ in line_matches:
        matches = _match_sequence(
            sample_lines[sample_line],
            submission_lines[submission_line],
            _character_similarity,
        )
        by_index = {}
        for sample_index, submission_index, score in matches:
            _, precision, recall = _character_scores(
                sample_lines[sample_line][sample_index],
                submission_lines[submission_line][submission_index],
            )
            by_index[sample_index] = score
            total_precision += precision
            total_recall += recall
        for index in range(len(sample_lines[sample_line])):
            value = by_index.get(index, 0.0)
            character_results.append({"line": sample_line + 1, "index": index + 1, "similarity": value})
            total += value
        matched_count += len(matches)

    matched_lines = {sample_line for sample_line, _, _ in line_matches}
    for sample_line, line in enumerate(sample_lines):
        if sample_line not in matched_lines:
            for index in range(len(line)):
                character_results.append({"line": sample_line + 1, "index": index + 1, "similarity": 0.0})

    character_results.sort(key=lambda item: (item["line"], item["index"]))
    sample_count = sum(len(line) for line in sample_lines)
    submission_count = sum(len(line) for line in submission_lines)
    return {
        "total": total,
        "total_precision": total_precision,
        "total_recall": total_recall,
        "sample_count": sample_count,
        "submission_count": submission_count,
        "matched_count": matched_count,
        "characters": character_results,
    }
