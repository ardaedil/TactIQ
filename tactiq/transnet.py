"""Optional native-frame TransNet V2 boundary inference with official PyTorch weights."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch


def thumbnail(frame):
    return cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()


def transition_peaks(probabilities, threshold=0.5):
    """Collapse each contiguous model-positive span to one representative frame."""
    if not 0 < threshold < 1:
        raise ValueError("TransNet threshold must be between zero and one.")
    scores = np.asarray(probabilities)
    active = np.flatnonzero(scores > threshold)
    spans = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    peaks = []
    for span in spans:
        if span.size:
            maxima = span[scores[span] == scores[span].max()]
            midpoint = (span[0]+span[-1])/2
            peaks.append(int(maxima[np.argmin(abs(maxima - midpoint))]))
    return peaks


class TransNetBoundaries:
    def __init__(self, home, device="cpu", batch=4):
        if batch < 1:
            raise ValueError("Batch size must be positive.")
        home = Path(home)
        source = home / "inference-pytorch/transnetv2_pytorch.py"
        weights = home / "transnetv2-pytorch-weights.pth"
        if not source.is_file() or not weights.is_file():
            raise FileNotFoundError("Prepare the pinned official TransNet V2 assets first.")
        spec = importlib.util.spec_from_file_location("transnetv2_upstream", source)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        self.device, self.batch = torch.device(device), batch
        self.model = upstream.TransNetV2()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def probabilities(self, frames):
        single, _ = self.transition_probabilities(frames)
        return single

    @torch.inference_mode()
    def transition_probabilities(self, frames):
        frames = np.asarray(frames, dtype=np.uint8)
        if frames.ndim != 4 or frames.shape[1:] != (27, 48, 3) or not len(frames):
            raise ValueError("Expected at least one 48x27 RGB thumbnail.")
        padded = np.pad(frames, ((25, 25 + (-len(frames) % 50)), (0, 0), (0, 0), (0, 0)), mode="edge")
        single, many = [], []
        starts = list(range(0, len(frames), 50))
        for i in range(0, len(starts), self.batch):
            blocks = np.stack([padded[start:start+100] for start in starts[i:i+self.batch]])
            logits, auxiliaries = self.model(torch.from_numpy(blocks).to(self.device))
            single.append(logits[:, 25:75, 0].sigmoid().reshape(-1).cpu().numpy())
            many.append(auxiliaries["many_hot"][:, 25:75, 0].sigmoid().reshape(-1).cpu().numpy())
        return np.concatenate(single)[:len(frames)], np.concatenate(many)[:len(frames)]

    def video_cuts(self, clip, threshold=0.5):
        capture = cv2.VideoCapture(str(clip))
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(thumbnail(frame))
        finally:
            capture.release()
        cuts = transition_peaks(self.probabilities(frames), threshold)
        return frozenset(frame for frame in cuts if frame > 0)
