"""Ball detection in overlapping crops and conservative image-space association."""

from collections import defaultdict
from dataclasses import dataclass
from math import dist, exp, hypot

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class BallCandidate:
    frame: int
    xy: tuple[float, float]
    confidence: float
    diameter_px: float


@dataclass(frozen=True)
class BallPoint:
    frame: int
    state: str
    xy: tuple[float, float] | None = None
    confidence: float | None = None
    segment: int | None = None
    source: str | None = None


@dataclass(frozen=True)
class BallConfig:
    max_step_px_1920: float = 45.0
    max_link_gap: int = 5
    max_prediction_gap: int = 3
    min_track_points: int = 4
    min_displacement_px_1920: float = 11.0


@dataclass
class PathEnd:
    score: float
    sample: BallCandidate
    previous: "PathEnd | None"
    velocity: tuple[float, float] | None


def lift_box(box, offset):
    """Convert a tile bounding box to the source image coordinate system."""
    x1, y1, x2, y2 = map(float, box)
    return ((x1 + x2) / 2 + offset[0], (y1 + y2) / 2 + offset[1]), max(x2 - x1, y2 - y1)


def tile_origins(lo, hi, size, overlap):
    end = max(lo, hi - size)
    return sorted(set(range(lo, end + 1, size - overlap)) | {end})


def deduplicate(candidates, tolerance):
    kept = []
    for point in sorted(candidates, key=lambda row: -row.confidence):
        if all(dist(point.xy, previous.xy) > tolerance for previous in kept):
            kept.append(point)
    return kept


def detect_clip(clip, weights, device, roi=(0.04, 0.07, 0.70, 0.70), tile_size=384, overlap=128):
    """Yield detections without using any tracking, reference events, or evaluation labels."""
    from ultralytics import YOLO

    if not 0 <= overlap < tile_size:
        raise ValueError("Tile overlap must be smaller than the tile.")
    model = YOLO(str(weights))
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"Cannot read {clip}.")
    width, height = (round(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    left, top, right, bottom = (round(value * size) for value, size in zip(roi, (width, height, width, height)))
    starts = [(x, y) for y in tile_origins(top, bottom, tile_size, overlap)
              for x in tile_origins(left, right, tile_size, overlap)]
    frame = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            tiles = [image[y:min(y+tile_size, height), x:min(x+tile_size, width)] for x, y in starts]
            outputs = model.predict(tiles, imgsz=640, conf=0.15, iou=0.45, max_det=12,
                                    device=device, half=device.startswith("cuda"), verbose=False)
            candidates = []
            for output, offset in zip(outputs, starts, strict=True):
                values = output.boxes
                for box, conf in zip(values.xyxy.cpu().numpy(), values.conf.cpu().numpy(), strict=True):
                    xy, diameter = lift_box(box, offset)
                    if 2 <= diameter <= width / 90 and left <= xy[0] <= right and top <= xy[1] <= bottom:
                        candidates.append(BallCandidate(frame, xy, float(conf), diameter))
            yield frame, deduplicate(candidates, 4 * width / 1920)
            frame += 1
    finally:
        capture.release()


def stationary_indices(candidates, width, frame_count):
    if not candidates:
        return set()
    tree = cKDTree([row.xy for row in candidates])
    horizon = max(45, frame_count // 3)
    neighbors = tree.query_ball_point([row.xy for row in candidates], r=4.2 * width / 1920)
    result = set()
    for index, group in enumerate(neighbors):
        times = {candidates[i].frame for i in group}
        if len(times) >= max(18, int(frame_count * 0.13)) and max(times) - min(times) >= horizon:
            result.add(index)
        elif len(times) >= 5 and max(times) - min(times) >= 4:
            cluster = [candidates[i] for i in group if dist(candidates[i].xy, candidates[index].xy) < 1.65 * width / 1920]
            if len({row.frame for row in cluster}) >= 5 and np.median([row.confidence for row in cluster]) < 0.42:
                result.add(index)
    return result


def best_pieces(rows, lower, upper, scale, config):
    """Find well-supported, finite-speed pieces, optimizing evidence over local rank."""
    ends = defaultdict(list)
    best = None
    for frame in range(lower, upper):
        for point in rows.get(frame, []):
            emission = 0.30 + point.confidence
            proposal = PathEnd(emission, point, None, None)
            for gap in range(1, config.max_link_gap + 1):
                for last in ends[frame - gap]:
                    dx, dy = (a - b for a, b in zip(point.xy, last.sample.xy, strict=True))
                    vx, vy = dx / gap, dy / gap
                    if hypot(vx, vy) > config.max_step_px_1920 * scale:
                        continue
                    delta_v = dist((vx, vy), last.velocity) / scale if last.velocity is not None else 0.0
                    if gap > 1 and delta_v > 10 + gap:
                        continue
                    diameter_ratio = abs(np.log(point.diameter_px / last.sample.diameter_px))
                    continuity = 0.32 * exp(-delta_v / 7.0)
                    cost = 0.24 * (gap - 1) + 0.019 * delta_v + 0.09 * diameter_ratio
                    score = last.score + emission + continuity - cost
                    if score > proposal.score:
                        velocity = ((0.72 * vx + 0.28 * last.velocity[0], 0.72 * vy + 0.28 * last.velocity[1])
                                    if last.velocity is not None else (vx, vy))
                        proposal = PathEnd(score, point, last, velocity)
            ends[frame].append(proposal)
            if best is None or proposal.score > best.score:
                best = proposal
    if best is None:
        return []
    route = []
    while best is not None:
        route.append(best.sample)
        best = best.previous
    route.reverse()
    first, last = route[0].frame, route[-1].frame
    if (len(route) < config.min_track_points or
            max(dist(row.xy, route[0].xy) for row in route) < config.min_displacement_px_1920 * scale or
            np.median([row.confidence for row in route]) < 0.26):
        # Short or low-confidence pieces cannot contribute to a visible track.
        accepted = []
    else:
        accepted = [route]
    return (best_pieces(rows, lower, first, scale, config) + accepted +
            best_pieces(rows, last + 1, upper, scale, config))


def associate(candidates, frame_count, width, config=BallConfig()):
    scale = width / 1920
    rows = defaultdict(list)
    flattened = sorted(candidates, key=lambda row: row.frame)
    stationary = stationary_indices(flattened, width, frame_count)
    for index, candidate in enumerate(flattened):
        if index not in stationary:
            rows[candidate.frame].append(candidate)
    pieces = best_pieces(rows, 0, frame_count, scale, config)
    output = [BallPoint(frame, "missing") for frame in range(frame_count)]
    for segment, points in enumerate(pieces):
        for row in points:
            output[row.frame] = BallPoint(row.frame, "observed", row.xy, row.confidence, segment, "detector")
        for first, second in zip(points, points[1:]):
            gap = second.frame - first.frame
            if not 1 < gap <= config.max_prediction_gap + 1:
                continue
            if dist(first.xy, second.xy) / gap > 25 * scale:
                continue
            for step in range(1, gap):
                fraction = step / gap
                xy = tuple(a + (b - a) * fraction for a, b in zip(first.xy, second.xy, strict=True))
                output[first.frame + step] = BallPoint(first.frame + step, "predicted", xy, None, segment, "bounded_gap")
    return output


def moving_blob(gray, background, prediction, radius, scale):
    """Return a compact bright foreground measurement near the predicted position."""
    x, y = map(round, prediction)
    left, top = max(0, x-radius), max(0, y-radius)
    right, bottom = min(gray.shape[1], x+radius+1), min(gray.shape[0], y+radius+1)
    if left >= right or top >= bottom:
        return None
    image = gray[top:bottom, left:right]
    diff = image.astype(np.int16) - background[top:bottom, left:right]
    mask = ((image > 152) & (diff >= 29)).astype(np.uint8)
    count, identifiers, props, centers = cv2.connectedComponentsWithStats(mask)
    scored = []
    for i in range(1, count):
        _, _, width, height, area = props[i]
        if not 3 <= area <= 50 * scale**2 or not 0.42 <= width / height <= 2.45:
            continue
        point = tuple(centers[i] + [left, top])
        if dist(point, prediction) > radius * 0.88:
            continue
        contrast = float(np.mean(diff[identifiers == i]))
        score = (0.46 * max(0.0, 1-dist(point, prediction)/radius) +
                 0.29 * min(1.0, contrast/100) + 0.18 * min(width, height)/max(width, height))
        if score >= 0.43:
            scored.append((score, point))
    scored.sort(reverse=True)
    if not scored or (len(scored) > 1 and scored[0][0] - scored[1][0] < 0.075):
        return None
    return scored[0]


def extend_airborne_track(clip, points, width):
    """Recover visible small blobs during a supported rapid release from a static camera."""
    capture = cv2.VideoCapture(str(clip))
    images = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()
    if len(images) != len(points):
        raise ValueError("Motion tracking source and detector clock differ.")
    background = np.median(np.stack(images[::9]), axis=0).astype(np.uint8)
    scale = width / 1920
    result = points.copy()
    for frame, anchor in enumerate(points[:-3]):
        if frame < 8 or anchor.state != "observed" or any(p.state == "observed" for p in points[frame+1:frame+4]):
            continue
        preceding = [p for p in points[frame-7:frame+1] if p.state == "observed" and p.segment == anchor.segment]
        if len(preceding) < 5:
            continue
        pair = preceding[-4]
        elapsed = anchor.frame - pair.frame
        velocity = np.subtract(anchor.xy, pair.xy) / elapsed
        if velocity[1] > -2.6 * scale or np.linalg.norm(velocity) < 4.0 * scale:
            continue
        track = []
        previous = anchor
        for later in range(frame + 1, min(frame + 23, len(points))):
            gap = later - previous.frame
            if gap > 2:
                break
            prediction = np.add(previous.xy, velocity * gap)
            radius = round((4 + 2 * gap) * scale + 0.22 * np.linalg.norm(velocity))
            if points[later].state == "observed" and dist(points[later].xy, prediction) < radius:
                break
            match = moving_blob(images[later], background, prediction, radius, scale)
            if match is None:
                continue
            score, xy = match
            step = np.subtract(xy, previous.xy) / gap
            if np.dot(step, velocity) < -1 or np.linalg.norm(step - velocity) > radius / gap:
                break
            velocity = velocity * 0.63 + step * 0.37
            previous = BallPoint(later, "observed", xy, score, anchor.segment, "motion")
            track.append(previous)
        if len(track) >= 4 and dist(track[0].xy, track[-1].xy) >= 12 * scale:
            for sample in track:
                result[sample.frame] = sample
    return result
