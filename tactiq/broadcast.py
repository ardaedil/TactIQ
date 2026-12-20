"""Broadcast perception and a shot-scoped tactical detector interface."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import supervision as sv
from sports.configs.soccer import SoccerPitchConfiguration

from .ball_tracking import BallPoint
from .broadcast_ball import associate_shots, full_frame_candidates, tiled_candidates
from .broadcast_calibration import CameraFit, DynamicCalibrator
from .broadcast_shots import Shot, ShotDetector, ShotType
from .broadcast_tracking import BroadcastTracker
from .kit_colors import stable_team, team_vote
from .possession import Contact, Possession, possession_frames
from .tactical_graph import Edge, GraphConfig, Node, graph_frame

FIELD = np.asarray(SoccerPitchConfiguration(width=6800, length=10500,
                                            penalty_box_width=4032, penalty_box_length=1650).vertices) / 100


@dataclass(frozen=True)
class Player:
    track: tuple[int, int]
    box_px: tuple[float, float, float, float]
    feet_px: tuple[float, float]
    detection_confidence: float
    team: int | None
    pitch_m: tuple[float, float] | None
    velocity_mps: tuple[float, float] | None
    visibility: str = "visible"


@dataclass(frozen=True)
class TacticalFrame:
    frame: int
    time_s: float
    shot: Shot
    camera: CameraFit
    players: tuple[Player, ...]
    ball: BallPoint
    possession: Possession
    passing_lanes: tuple[Edge, ...] = ()
    defensive_lines: tuple[tuple[tuple[int, int], ...], ...] = ()

    @property
    def supports_tactics(self):
        return self.shot.supports_tactics and self.camera.quality >= 0.42


@dataclass(frozen=True)
class TacticalEvent:
    kind: str
    start_s: float
    end_s: float
    tracks: tuple[tuple[int, int], ...]
    evidence: tuple[str, ...]
    quality: float
    rejection_reason: str | None = None


class TacticalDetector(Protocol):
    def reset(self) -> None: ...

    def update(self, frame: TacticalFrame) -> tuple[TacticalEvent, ...]: ...


class TacticalEngine:
    def __init__(self, detectors=()):
        self.detectors = tuple(detectors)

    def update(self, frame):
        if frame.shot.cut or not frame.supports_tactics:
            for detector in self.detectors:
                detector.reset()
        if not frame.supports_tactics:
            return ()
        return tuple(event for detector in self.detectors for event in detector.update(frame))


class BroadcastModels:
    def __init__(self, models: Path, device):
        from ultralytics import YOLO

        self.device = device
        self.people, self.pitch, self.ball = (YOLO(str(models / f"football-{role}-detection.pt"))
                                              for role in ("player", "pitch", "ball"))

    def infer_pitch(self, image):
        result = self.pitch.predict(image, imgsz=640, device=self.device, half=self.device.startswith("cuda"),
                                    verbose=False)[0]
        return sv.KeyPoints.from_ultralytics(result)

    def infer_people(self, image):
        result = self.people.predict(image, imgsz=1280, conf=0.25, device=self.device,
                                     half=self.device.startswith("cuda"), verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        return detections[detections.class_id == 2]


def field_evidence(keypoints, minimum_confidence=0.7):
    if len(keypoints.xy) == 0 or keypoints.xy.shape[1] != len(FIELD):
        return (), ()
    pixels = keypoints.xy[0]
    good = np.isfinite(pixels).all(axis=1) & (pixels > 1).all(axis=1)
    if keypoints.confidence is not None:
        good &= keypoints.confidence[0] >= minimum_confidence
    return FIELD[good], pixels[good]


def vote_box(frame, box, palette):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    h, w = frame.shape[:2]
    a, c = np.clip(np.rint([x1 + 0.23 * width, x2 - 0.23 * width]).astype(int), 0, w)
    b, d = np.clip(np.rint([y1 + 0.19 * height, y1 + 0.55 * height]).astype(int), 0, h)
    return team_vote(frame[b:d, a:c], palette)


def possession_for_shots(balls, players, fits, shots, width):
    results = [Possession(i, "unknown") for i in range(len(balls))]
    live = [shot.supports_tactics and fit.quality >= 0.42 for shot, fit in zip(shots, fits, strict=True)]
    start = 0
    while start < len(balls):
        if not live[start]:
            start += 1
            continue
        end = start + 1
        while end < len(balls) and live[end] and shots[start].number == shots[end].number:
            end += 1
        local = []
        contacts, ground, last = {}, {}, {}
        for i in range(start, end):
            index = i - start
            local.append(replace(balls[i], frame=index))
            roster = []
            for player in players[i]:
                if player.team is None:
                    continue
                identity = player.track[1]
                prev = last.get(identity)
                step = tuple(np.subtract(player.feet_px, prev[1])) if prev and prev[0] == i - 1 else None
                last[identity] = i, player.feet_px
                roster.append(Contact(identity, player.team, player.feet_px, player.box_px[3] - player.box_px[1],
                                      player.pitch_m, step))
            contacts[index] = roster
            if local[-1].state == "observed":
                pitch = fits[i].project_feet([local[-1].xy])[0]
                if np.isfinite(pitch).all():
                    ground[index] = tuple(map(float, pitch))
        results[start:end] = [replace(row, frame=start + row.frame)
                              for row in possession_frames(local, contacts, ground, width / 1920)]
        start = end
    return results


def analyze_broadcast(clip, models, *, classifier=None, tracker="bytetrack", palette=None,
                      detectors=(), ball_sizes=(384, 512), ball_imgsz=None, camera_provider=None, boundary_frames=None):
    """Analyze a local video. Ambiguous shot types can retain diagnostics only."""
    capture = cv2.VideoCapture(str(clip))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise ValueError(f"Cannot read video clock for {clip}.")
    tracker = BroadcastTracker(tracker, fps)
    segmenter, camera, engine = ShotDetector(classifier, boundary_frames), DynamicCalibrator(), TacticalEngine(detectors)
    clocks, shots, fits, rosters, candidates, motions = [], [], [], [], [], []
    votes, eligible, previous = defaultdict(Counter), Counter(), {}
    epoch, frame_shape = 0, None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_shape is not None and frame_shape != frame.shape[:2]:
                raise ValueError("Use a consistent decoded resolution within a broadcast analysis.")
            frame_shape = frame.shape[:2]
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            index = len(clocks)
            if not np.isfinite(now) or now < 0 or (index and now <= clocks[-1]):
                now = clocks[-1] + 1 / fps if index else 0.0
            shot = segmenter.update(frame)
            if shot.cut:
                tracker.reset()
                epoch += 1
                previous.clear()
            if shot.kind == ShotType.MAIN:
                if camera_provider is None:
                    fit = camera.update(frame, *field_evidence(models.infer_pitch(frame)), cut=shot.cut)
                else:
                    fit = camera.update(frame, cut=shot.cut, observation=camera_provider(frame))
                people = models.infer_people(frame)
                associations = tracker.update(frame, people.xyxy, people.confidence)
                if ball_imgsz is None:
                    ball = tiled_candidates(models.ball, frame, index, models.device, ball_sizes)
                else:
                    ball = full_frame_candidates(models.ball, frame, index, models.device, ball_imgsz)
            else:
                if not shot.cut and shots and shots[-1].kind == ShotType.MAIN:
                    tracker.reset()
                    epoch += 1
                    previous.clear()
                camera.reset()
                fit, associations, ball = CameraFit(reason="unsupported_view"), {}, ()
            roster = []
            current = {}
            for detection, identity in associations.items():
                box = tuple(map(float, people.xyxy[detection]))
                foot = (box[0] + box[2]) / 2, box[3]
                point = fit.project_feet([foot])[0]
                height, width = frame_shape
                partial = box[0] <= 1 or box[1] <= 1 or box[2] >= width - 1 or box[3] >= height - 1
                xy = (tuple(map(float, point))
                      if not partial and fit.quality >= 0.42 and np.isfinite(point).all() else None)
                key = (epoch, identity)
                team = None
                if palette and people.confidence[detection] >= 0.5:
                    category = vote_box(frame, box, palette)
                    eligible[key] += 1
                    if category is not None:
                        votes[key][category] += 1
                    team = stable_team(votes[key], eligible[key])
                prior = previous.get(key)
                dt = now - prior[0] if prior else 0
                velocity = tuple(np.subtract(xy, prior[1]) / dt) if xy is not None and 0 < dt < 0.15 else None
                if xy is not None:
                    current[key] = now, xy
                roster.append(Player(key, box, foot, float(people.confidence[detection]), team, xy, velocity,
                                     "partially_visible" if partial else "visible"))
            previous = current
            clocks.append(now)
            shots.append(shot)
            fits.append(fit)
            rosters.append(tuple(roster))
            candidates.append(ball)
            motions.append(camera.motion)
    finally:
        capture.release()
    if not clocks:
        raise ValueError(f"No decoded frames in {clip}.")
    balls = associate_shots(candidates, motions, [shot.number for shot in shots], frame_shape)
    possession = possession_for_shots(balls, rosters, fits, shots, frame_shape[1])
    pairs = []
    for i, (time, shot, fit, roster, ball, control) in enumerate(zip(clocks, shots, fits, rosters, balls, possession, strict=True)):
        state = TacticalFrame(i, time, shot, fit, roster, ball, control)
        if state.supports_tactics:
            nodes = [Node(p.track[1], p.track[0], p.team, p.pitch_m, p.feet_px, p.detection_confidence,
                          0.0, p.velocity_mps)
                     for p in roster if p.team is not None and p.pitch_m is not None]
            graph = graph_frame(i, time, True, nodes, GraphConfig())
            # The existing graph container has a holdout field. Broadcast fit residuals
            # use the inference landmarks and cannot serve as independent holdouts.
            state = replace(state, passing_lanes=tuple(replace(edge, holdout_px=None)
                                                      for edge in graph.edges.values()))
        pairs.append((state, engine.update(state)))
    return pairs


def main():
    from .pipeline import select_device

    parser = argparse.ArgumentParser(description="Analyze a local broadcast and write numeric diagnostics.")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tracker", choices=BroadcastTracker.names, default="bytetrack")
    parser.add_argument("--pnl-source", type=Path)
    parser.add_argument("--shot-model", type=Path)
    parser.add_argument("--transnet-home", type=Path, help="Use local TransNet V2 boundaries for offline analysis.")
    parser.add_argument("--transnet-threshold", type=float, default=0.5)
    parser.add_argument("--ball-full-frame", type=int, choices=(640, 1280),
                        help="Use full-frame detector inference instead of tiled crops.")
    parser.add_argument("--palette", nargs=2, choices=("blue", "white", "red"))
    args = parser.parse_args()
    if args.palette and len(set(args.palette)) != 2:
        parser.error("The two jersey colors must be distinct.")
    device = select_device(args.device)
    camera, classifier = None, None
    if args.pnl_source:
        from .pnlcalib_adapter import PnLCalib

        camera = PnLCalib(args.pnl_source, args.models / "pnlcalib", device)
    if args.shot_model:
        from .shot_classifier import ShotClassifier

        classifier = ShotClassifier(args.shot_model)
    boundaries = None
    if args.transnet_home:
        from .transnet import TransNetBoundaries

        boundaries = TransNetBoundaries(args.transnet_home, device).video_cuts(args.clip, args.transnet_threshold)
    states = analyze_broadcast(args.clip, BroadcastModels(args.models, device), classifier=classifier,
                               palette=args.palette, tracker=args.tracker, ball_imgsz=args.ball_full_frame,
                               camera_provider=camera, boundary_frames=boundaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for state, events in states:
            output = {"frame": state.frame, "time_s": state.time_s, "shot": asdict(state.shot),
                      "calibration": {"method": state.camera.method, "quality": state.camera.quality,
                                      "reason": state.camera.reason, "age": state.camera.age,
                                      "pose_available": state.camera.pose is not None},
                      "players": [asdict(row) for row in state.players], "ball": asdict(state.ball),
                      "possession": asdict(state.possession), "passing_lanes": [asdict(row) for row in state.passing_lanes],
                      "events": [asdict(event) for event in events]}
            stream.write(json.dumps(output, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
