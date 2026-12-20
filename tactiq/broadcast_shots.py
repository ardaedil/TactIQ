"""Shot boundaries and conservative broadcast view classification."""

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


class ShotType(str, Enum):
    MAIN = "main"
    CLOSE_UP = "close_up"
    GOAL_REPLAY = "goal_replay"
    REPLAY = "replay"
    REVERSE = "reverse"
    CELEBRATION = "celebration"
    CROWD = "crowd"
    NON_PLAYING = "non_playing"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ShotPrediction:
    kind: ShotType
    confidence: float
    confirmed_live: bool = False


@dataclass(frozen=True)
class Shot:
    number: int
    cut: bool
    kind: ShotType
    score: float
    confirmed_live: bool

    @property
    def supports_tactics(self):
        return self.kind == ShotType.MAIN and self.confirmed_live


class ShotDetector:
    def __init__(self, classifier=None, boundary_frames=None):
        """Classifier consumes pixels and returns an optional ShotPrediction."""
        self.classifier = classifier
        self.previous = None
        self.number = 0
        self.boundary_frames = None if boundary_frames is None else frozenset(boundary_frames)
        self.frame_index = -1

    def update(self, frame):
        self.frame_index += 1
        thumb = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (29, 38, 28), (92, 255, 255))
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 12], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
        cut, change = self.previous is None, 0.0
        if self.previous is not None:
            prev_gray, prev_hist = self.previous
            change = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            spatial = float(cv2.absdiff(prev_gray, gray).mean()) / 255
            if self.boundary_frames is None and (change > 0.42 or spatial > 0.15):
                # Phase correlation protects rapid pans when the textures still align.
                _, response = cv2.phaseCorrelate(prev_gray.astype(np.float32), gray.astype(np.float32))
                cut = change > 0.65 or (response < 0.22 and (change > 0.42 or spatial > 0.15))
            if self.boundary_frames is not None:
                cut = self.frame_index in self.boundary_frames
        self.number += int(cut)
        self.previous = gray, hist
        prediction = self.classifier(frame) if self.classifier else None
        if prediction is not None and (prediction.kind == ShotType.UNKNOWN or prediction.confidence >= 0.8):
            return Shot(self.number, cut, prediction.kind, prediction.confidence, prediction.confirmed_live)
        coverage = float(np.count_nonzero(grass)) / grass.size
        _, _, components, _ = cv2.connectedComponentsWithStats(grass)
        largest = max(components[1:, cv2.CC_STAT_AREA], default=0) / grass.size
        if coverage > 0.44 and largest > 0.33:
            return Shot(self.number, cut, ShotType.MAIN, coverage, False)
        if gray.std() < 5:
            return Shot(self.number, cut, ShotType.NON_PLAYING, 0.9, False)
        return Shot(self.number, cut, ShotType.UNKNOWN, 1 - min(1.0, change), False)
