"""Observed-only tracker adapters using common current-frame detections."""

from types import SimpleNamespace

import cv2
import numpy as np
import supervision as sv


def shirt_features(frame, boxes):
    """Use upper and lower torso color histograms as a lightweight appearance cue."""
    height, width = frame.shape[:2]
    output = []
    for x, y, w, h in boxes[:, :4]:
        left, right = np.clip(np.rint([x - 0.30 * w, x + 0.30 * w]).astype(int), 0, width)
        low, middle, high = np.clip(np.rint([y - 0.31 * h, y - 0.10 * h, y + 0.15 * h]).astype(int), 0, height)
        parts = []
        for start, end in ((low, middle), (middle, high)):
            crop = frame[start:end, left:right]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 4], [0, 180, 0, 256, 0, 256]).ravel()
                parts.append(np.sqrt(hist / hist.sum()))
            else:
                parts.append(np.zeros(96, np.float32))
        feature = np.concatenate(parts)
        if not feature.any():
            feature.fill(1 / np.sqrt(len(feature)))
        output.append(feature)
    return output


class BroadcastTracker:
    names = ("bytetrack", "botsort", "botsort_appearance")

    def __init__(self, name, fps):
        if name not in self.names:
            raise ValueError(f"Unknown tracker: {name}")
        self.name = name
        self.fps = round(fps)
        self.reset()

    def reset(self):
        if self.name == "bytetrack":
            self.impl = sv.ByteTrack(frame_rate=self.fps, minimum_consecutive_frames=3)
        else:
            from ultralytics.trackers.bot_sort import BOTSORT

            class IndexedBoTSort(BOTSORT):
                def init_track(self, results, img=None):
                    tracks = super().init_track(results, img)
                    for track, index in zip(tracks, results.indices, strict=True):
                        track.idx = int(index)
                    return tracks

            appearance = self.name == "botsort_appearance"
            self.impl = IndexedBoTSort(SimpleNamespace(track_high_thresh=0.25, track_low_thresh=0.1,
                                                new_track_thresh=0.25, track_buffer=30, match_thresh=0.8,
                                                fuse_score=True, gmc_method="sparseOptFlow",
                                                proximity_thresh=0.50, appearance_thresh=0.90,
                                                with_reid=appearance, model="auto"), self.fps)
            if appearance:
                self.impl.encoder = shirt_features

    def update(self, frame, boxes, confidence):
        """Return detection-index to track-ID associations only for current boxes."""
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        confidence = np.asarray(confidence, np.float32)
        if len(boxes) != len(confidence):
            raise ValueError("Each box needs a detection score.")
        if self.name == "bytetrack":
            tracked = self.impl.update_with_detections(sv.Detections(
                xyxy=boxes, confidence=confidence, class_id=np.zeros(len(boxes), dtype=int),
                data={"index": np.arange(len(boxes))}))
            return {int(index): int(track) for index, track in zip(tracked.data["index"], tracked.tracker_id, strict=True)} if len(tracked) else {}
        tracks = self.impl.update(IndexedDetections(boxes, confidence, np.arange(len(boxes))), frame)
        return {int(row[-1]): int(row[4]) for row in tracks}


class IndexedDetections:
    def __init__(self, boxes, confidence, indices):
        self.xyxy, self.conf, self.indices = boxes, confidence, indices
        self.cls = np.zeros(len(boxes), np.float32)

    def __getitem__(self, selection):
        return IndexedDetections(self.xyxy[selection], self.conf[selection], self.indices[selection])

    def __len__(self):
        return len(self.xyxy)

    @property
    def xywh(self):
        return np.column_stack(((self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2, self.xyxy[:, 2:] - self.xyxy[:, :2]))
