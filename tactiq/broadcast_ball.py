"""Tile the visible image and associate the ball in shot-local stabilized pixels."""

from dataclasses import replace

import numpy as np

from .ball_tracking import BallCandidate, BallPoint, associate, deduplicate, lift_box, tile_origins
from .broadcast_calibration import transform


def full_frame_candidates(model, image, frame, device, imgsz=1280):
    height, width = image.shape[:2]
    result = model.predict(image, imgsz=imgsz, conf=0.15, iou=0.45, max_det=12,
                           device=device, half=device.startswith("cuda"), verbose=False)[0]
    return keep_candidates(result, (0, 0), frame, width, height)


def keep_candidates(result, offset, frame, width, height):
    candidates = []
    for box, confidence in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), strict=True):
        xy, diameter = lift_box(box, offset)
        if 2 <= diameter <= min(width, height) * 0.06 and 0 <= xy[0] < width and 0 <= xy[1] < height:
            candidates.append(BallCandidate(frame, xy, float(confidence), diameter))
    return candidates


def tiled_candidates(model, image, frame, device, sizes=(384,), overlap=96):
    height, width = image.shape[:2]
    raw = []
    for size in sizes:
        if overlap >= size:
            raise ValueError("Tile overlap must be smaller than every tile.")
        origins = [(x, y) for y in tile_origins(0, height, size, overlap)
                   for x in tile_origins(0, width, size, overlap)]
        tiles = [image[y:y + size, x:x + size] for x, y in origins]
        outputs = model.predict(tiles, imgsz=640, conf=0.15, iou=0.45, max_det=12,
                                device=device, half=device.startswith("cuda"), verbose=False)
        for result, offset in zip(outputs, origins, strict=True):
            raw.extend(keep_candidates(result, offset, frame, width, height))
    return deduplicate(raw, max(2, 4 * width / 1920))


def associate_shots(rows, motions, shot_ids, image_shape, *, stabilize=True):
    """Use camera motion within each shot. Break the ball path when alignment is lost."""
    count = len(rows)
    height, width = image_shape[:2]
    if len(motions) != count or len(shot_ids) != count:
        raise ValueError("Ball candidates, shot IDs and motion must share a frame clock.")
    bounds = [0]
    for i in range(1, count):
        if shot_ids[i] != shot_ids[i - 1] or (stabilize and motions[i] is None):
            bounds.append(i)
    bounds.append(count)
    tracked = [BallPoint(i, "missing") for i in range(count)]
    next_segment = 0
    for first, stop in zip(bounds, bounds[1:]):
        matrix = np.eye(3)
        poses, candidates = [], []
        for i in range(first, stop):
            if stabilize and i > first:
                matrix = motions[i] @ matrix
            poses.append(matrix)
            inverse = np.linalg.inv(matrix)
            for row in rows[i]:
                xy, shifted = transform(inverse, [row.xy, (row.xy[0] + row.diameter_px, row.xy[1])])
                if np.isfinite([xy, shifted]).all():
                    candidates.append(BallCandidate(i - first, tuple(xy), row.confidence,
                                                    float(np.linalg.norm(shifted - xy))))
        for row in associate(candidates, stop - first, width):
            if row.xy is None:
                continue
            xy = transform(poses[row.frame], [row.xy])[0]
            if np.isfinite(xy).all() and 0 <= xy[0] < width and 0 <= xy[1] < height:
                index = first + row.frame
                tracked[index] = replace(row, frame=index, xy=tuple(map(float, xy)), segment=next_segment + row.segment)
        next_segment = 1 + max((row.segment for row in tracked[first:stop] if row.segment is not None),
                               default=next_segment - 1)
    return tracked
