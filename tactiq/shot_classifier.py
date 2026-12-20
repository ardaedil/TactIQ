"""A portable, trainable shot classifier with abstention on ambiguous views."""

import json
from pathlib import Path

import cv2
import numpy as np

from .broadcast_shots import ShotPrediction, ShotType


def describe_frame(frame):
    image = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 110)
    grass = cv2.inRange(hsv, (29, 38, 28), (92, 255, 255))
    features = []
    for mask in (grass, edges, hsv[:, :, 1], hsv[:, :, 2]):
        features.extend(mask.reshape(4, 24, 4, 40).mean(axis=(1, 3)).ravel() / 255)
    histogram = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    features.extend(histogram / max(1, histogram.sum()))
    return np.array(features)


class ShotClassifier:
    def __init__(self, weights_file, threshold=0.85):
        weights = json.loads(Path(weights_file).read_text(encoding="utf-8"))
        self.classes = [ShotType(label) for label in weights["classes"]]
        self.coef, self.intercept = np.asarray(weights["coef"]), np.asarray(weights["intercept"])
        self.mean, self.scale = np.asarray(weights["mean"]), np.asarray(weights["scale"])
        self.threshold = threshold
        self.abstain_as_unknown = bool(weights.get("abstain_as_unknown", False))

    def __call__(self, frame):
        return self.predict_features(describe_frame(frame))

    def predict_features(self, vector):
        features = (vector - self.mean) / self.scale
        logits = self.coef @ features + self.intercept
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        probability = float(probabilities[index])
        if probability < self.threshold:
            return ShotPrediction(ShotType.UNKNOWN, probability) if self.abstain_as_unknown else None
        # Live play needs separate replay/time evidence. A wide replay can resemble the live shot.
        return ShotPrediction(self.classes[index], probability)
