"""Run the Phase 1 baseline on a short, continuous soccer clip."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from sports.common.ball import BallTracker
from tqdm import tqdm
from ultralytics import YOLO

from .calibration import audit_pitch, audit_projections, estimate_view, fit_pitch, project_feet
from .visualization import ReplayRenderer, write_replay

BALL, GOALKEEPER, PLAYER, REFEREE = range(4)
CLASS_NAMES = ("ball", "goalkeeper", "player", "referee")


@dataclass
class FrameAnalysis:
    people: sv.Detections
    pitch_xy: np.ndarray
    inliers: int
    ball_xy: np.ndarray
    ball_confidence: float | None


@dataclass
class FrameEvidence:
    timestamp_s: float
    people: sv.Detections
    raw_pitch_xy: np.ndarray
    track_by_detection: dict[int, int]
    calibration: dict
    projection_checks: list[tuple[str, float | None]]
    wide_ball: sv.Detections
    tiled_ball: sv.Detections
    legacy_ball_box: np.ndarray | None


@dataclass
class InferenceEvidence:
    frames: list[FrameEvidence] = field(default_factory=list)
    team_votes: dict[int, Counter] = field(default_factory=dict)


def select_device(requested: str) -> str:
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a GPU. Use --device cpu.")
    return "cuda:0" if requested == "cuda" else "cpu"


def read_video_info(clip: Path) -> sv.VideoInfo:
    # Supervision on this version rounds frame rates down to an integer.
    capture = cv2.VideoCapture(str(clip))
    try:
        return sv.VideoInfo(
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=capture.get(cv2.CAP_PROP_FPS),
            total_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def find_teams(
    crops: list[np.ndarray], identities: list[int], device: str, models: Path,
    team_votes: dict[int, Counter] | None = None,
) -> dict[int, int]:
    if len(crops) < 8:
        logging.warning("Only %s usable player crops. Team markers will be neutral.", len(crops))
        return {}

    from sports.common import team

    checkpoint = models / "siglip-base-patch16-224"
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing SigLIP in {checkpoint}. Run scripts/prepare_sample.py.")
    original_model_path = team.SIGLIP_MODEL_PATH
    team.SIGLIP_MODEL_PATH = str(checkpoint.resolve())
    try:
        classifier = team.TeamClassifier(device=device, batch_size=24)
    finally:
        team.SIGLIP_MODEL_PATH = original_model_path
    classifier.reducer.set_params(random_state=42, n_jobs=1)
    classifier.cluster_model.set_params(random_state=42, n_init=10)
    classifier.fit(crops)
    votes = defaultdict(Counter)
    for identity, label in zip(identities, classifier.cluster_model.labels_, strict=True):
        votes[identity][int(label)] += 1
    if team_votes is not None:
        team_votes.update(votes)
    teams = {}
    for identity, counts in votes.items():
        label, count = counts.most_common(1)[0]
        if count / counts.total() >= 0.65:
            teams[identity] = label
    return teams


def timestamped_frames(clip: Path):
    """Yield decoder presentation times along with the actual frames."""
    capture = cv2.VideoCapture(str(clip))
    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                return
            yield frame, capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    finally:
        capture.release()


def analyze(
    clip: Path, models: Path, info: sv.VideoInfo, device: str,
    evidence: InferenceEvidence | None = None, *, tiled_ball: bool = True,
) -> tuple[list[FrameAnalysis], dict[int, int], Counter]:
    weights = {
        role: models / f"football-{role}-detection.pt" for role in ("player", "pitch", "ball")
    }
    for path in weights.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_sample.py first.")
    people_model, pitch_model, ball_model = (YOLO(str(path)) for path in weights.values())
    if tuple(people_model.names.get(i) for i in range(4)) != CLASS_NAMES:
        raise ValueError(f"Unexpected class mapping in the player detector: {people_model.names}")
    tracker = sv.ByteTrack(frame_rate=round(info.fps), minimum_consecutive_frames=3)
    ball_tracker = BallTracker(buffer_size=5)
    crops, identities, frames = [], [], []
    detector_counts = Counter()
    sampled_tracks = set()
    use_half = device.startswith("cuda")

    def detect_ball_slice(frame: np.ndarray) -> sv.Detections:
        output = ball_model.predict(
            frame, imgsz=640, conf=0.35, device=device, half=use_half, verbose=False,
        )[0]
        return sv.Detections.from_ultralytics(output)

    # Use the dedicated model when the wide-frame detector has no confident ball.
    ball_slicer = sv.InferenceSlicer(
        callback=detect_ball_slice, slice_wh=(640, 640), overlap_ratio_wh=None,
        overlap_wh=(128, 128), thread_workers=1,
    )
    decoded = (timestamped_frames(clip) if evidence is not None else
               ((frame, None) for frame in sv.get_video_frames_generator(clip)))
    for index, (frame, timestamp) in enumerate(tqdm(
        decoded, total=info.total_frames, desc="Tracking and mapping"
    )):
        detection = sv.Detections.from_ultralytics(people_model.predict(
            frame, imgsz=1280, conf=0.25, device=device, half=use_half, verbose=False,
        )[0])
        detector_counts.update(CLASS_NAMES[class_id] for class_id in detection.class_id)
        detections_people = detection[detection.class_id != BALL]
        if evidence is not None:
            detections_people.data["observation_index"] = np.arange(len(detections_people))
            tracked_input = detections_people[:]
        else:
            tracked_input = detections_people
        people = tracker.update_with_detections(tracked_input)
        for detection_index in np.flatnonzero(people.class_id == PLAYER):
            identity = int(people.tracker_id[detection_index])
            if identity in sampled_tracks and index % max(1, round(info.fps * 0.6)) != 0:
                continue
            x1, y1, x2, y2 = people.xyxy[detection_index]
            # Target the jersey, reducing background and shorts in the appearance crop.
            jersey = (x1 + (x2 - x1) * 0.12, y1 + (y2 - y1) * 0.12,
                      x2 - (x2 - x1) * 0.12, y1 + (y2 - y1) * 0.65)
            crop = sv.crop_image(frame, np.array(jersey))
            if min(crop.shape[:2]) >= 4:
                crops.append(crop.copy())
                identities.append(identity)
                sampled_tracks.add(identity)

        field = pitch_model.predict(
            frame, imgsz=640, device=device, half=use_half, verbose=False,
        )[0]
        keypoints = sv.KeyPoints.from_ultralytics(field)
        if evidence is not None:
            fit = fit_pitch(keypoints, frame.shape)
            view, inliers = fit.view, fit.inliers if fit.view is not None else 0
        else:
            view, inliers = estimate_view(keypoints, frame.shape)
        wide_ball = detection[detection.class_id == BALL]
        ball = wide_ball[wide_ball.confidence >= 0.35]
        tiled_detections = sv.Detections.empty()
        if tiled_ball and not len(ball):
            detector_counts["ball_fallback_frames"] += 1
            tiled_detections = ball_slicer(frame).with_nms(threshold=0.1)
            ball = tiled_detections
        ball = ball_tracker.update(ball)
        frames.append(FrameAnalysis(
            people, project_feet(view, people), inliers,
            ball.get_anchors_coordinates(sv.Position.CENTER),
            float(ball.confidence[0]) if len(ball) else None,
        ))
        if evidence is not None:
            refits = []
            quality = audit_pitch(fit, frame.shape, refits)
            raw_pitch = project_feet(view, detections_people)
            checks = audit_projections(
                fit, quality, refits, detections_people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER),
                raw_pitch, info.width,
            )
            evidence.frames.append(FrameEvidence(
                timestamp, detections_people, raw_pitch,
                dict(zip(people.data.get("observation_index", []), people.tracker_id, strict=True)),
                quality, checks, wide_ball, tiled_detections,
                ball.xyxy[0] if len(ball) else None,
            ))

    if not frames:
        raise ValueError(f"No frames could be decoded from {clip}")
    del people_model, pitch_model, ball_model, ball_slicer
    if use_half:
        torch.cuda.empty_cache()
    return frames, find_teams(
        crops, identities, device, models, evidence.team_votes if evidence is not None else None,
    ), detector_counts


def summarize(
    frames: list[FrameAnalysis], teams: dict[int, int], detector_counts: Counter
) -> dict:
    lengths = Counter()
    tracked_classes = Counter()
    team_observations = Counter()
    for item in frames:
        for class_id, identity in zip(item.people.class_id, item.people.tracker_id, strict=True):
            tracked_classes[CLASS_NAMES[class_id]] += 1
            if class_id == PLAYER:
                lengths[int(identity)] += 1
                team_observations[teams.get(int(identity), "unknown")] += 1
    return {
        "processed_frames": len(frames),
        "detector_observations": {name: detector_counts[name] for name in CLASS_NAMES},
        "dedicated_ball_inference_frames": detector_counts["ball_fallback_frames"],
        "frames_with_ball_candidate": sum(item.ball_confidence is not None for item in frames),
        "tracked_observations": dict(tracked_classes),
        "outfield_track_ids": len(lengths),
        "outfield_track_ids_100_frames_or_more": sum(n >= 100 for n in lengths.values()),
        "longest_outfield_track_frames": max(lengths.values(), default=0),
        "outfield_team_observations": {str(key): count for key, count in team_observations.items()},
        "frames_with_accepted_pitch_fit": sum(item.inliers > 0 for item in frames),
        "median_pitch_inliers": float(np.median([item.inliers for item in frames])),
        "in_bounds_pitch_positions": sum(int(np.isfinite(item.pitch_xy[:, 0]).sum()) for item in frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--source-label", help="Footage attribution to display on the replay.")
    parser.add_argument("--output", type=Path, default=Path("outputs/videos/tactiq-baseline.mp4"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/analytics/baseline.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.clip.resolve() == args.output.resolve():
        parser.error("The input clip and output video must use different paths.")
    device = select_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    info = read_video_info(args.clip)
    if info.fps <= 0 or info.total_frames <= 0:
        parser.error("The input must provide readable video frames and a valid frame rate.")
    duration = info.total_frames / info.fps
    if duration > 30:
        parser.error("Trim the clip to 30 seconds or less for this short-clip prototype.")
    print(f"{device} | {info.width}x{info.height} | {info.fps:g} fps | {duration:.2f}s", flush=True)
    frames, teams, detections = analyze(args.clip, args.models, info, device)
    renderer = ReplayRenderer(teams, info.fps, len(frames), args.source_label or args.clip.name)
    write_replay(args.clip, args.output, info, frames, renderer)
    metrics = {"input": str(args.clip), "device": device, "source_fps": info.fps}
    metrics.update(summarize(frames, teams, detections))
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
