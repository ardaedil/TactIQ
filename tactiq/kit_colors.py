"""Assign observed tracks to reviewed jersey palettes without using dataset IDs."""

from collections import Counter, defaultdict
from dataclasses import replace

import cv2
import numpy as np


def kit_scores(jersey):
    blue, green, red = jersey.astype(np.int16).transpose(2, 0, 1)
    bright = np.maximum(np.maximum(blue, green), red)
    dark = np.minimum(np.minimum(blue, green), red)
    masks = {
        "blue": (blue >= 65) & (blue >= 1.12 * green + 9) & (blue >= red + 24),
        "white": (bright >= 115) & (bright - dark <= np.maximum(42, 0.28 * bright)),
        "red": (red >= 74) & (red >= 1.20 * green + 10) & (red >= 1.14 * blue + 8),
    }
    return {color: float(mask.mean()) for color, mask in masks.items()}


def team_vote(jersey, palette):
    if jersey.size == 0:
        return None
    scores = kit_scores(jersey)
    leading, other = sorted(((scores[color], i) for i, color in enumerate(palette)), reverse=True)
    return leading[1] if leading[0] >= 0.17 and leading[0] - other[0] >= 0.105 else None


def stable_team(votes, eligible):
    if not votes:
        return None
    team, count = votes.most_common(1)[0]
    if count >= 5 and count / votes.total() >= 0.82 and count / eligible >= 0.55:
        return team
    return None


def assign_kits(clip, evidence, palette):
    if len(palette) != 2 or len(set(palette)) != 2 or not set(palette) <= {"blue", "white", "red"}:
        raise ValueError("Supply two distinct supported jersey colors.")
    capture = cv2.VideoCapture(str(clip))
    votes = defaultdict(Counter)
    eligible = Counter()
    try:
        for frame in evidence.clock:
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode kit evidence at frame {frame}.")
            if frame % 3:
                continue
            h, w = image.shape[:2]
            for track, row in evidence.observed_boxes.get(frame, {}).items():
                if row["object_class"] != "player" or float(row["confidence"]) < 0.5:
                    continue
                x1, y1, x2, y2 = (float(row[key]) for key in ("x1_px", "y1_px", "x2_px", "y2_px"))
                width, height = x2 - x1, y2 - y1
                a = max(0, round(x1 + width * 0.23))
                b = max(0, round(y1 + height * 0.19))
                c = min(w, round(x2 - width * 0.23))
                d = min(h, round(y1 + height * 0.55))
                if not (c - a >= 2 and d - b >= 3):
                    continue
                eligible[track] += 1
                winner = team_vote(image[b:d, a:c], palette)
                if winner is not None:
                    votes[track][winner] += 1
    finally:
        capture.release()
    assignments = {track: stable_team(votes[track], count) for track, count in eligible.items()}
    evidence.samples = [replace(row, team=assignments.get(row.track)) for row in evidence.samples]
    for tracked in evidence.observed_boxes.values():
        for track, row in tracked.items():
            if row["object_class"] == "player":
                team = assignments.get(track)
                row["team_id"] = str(team) if team is not None else ""
    return {track: {"team": assignments[track], "votes": dict(votes[track]), "eligible_crops": count}
            for track, count in sorted(eligible.items())}
