"""Build spatial graphs from observed, calibrated player tracks."""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from math import hypot, isfinite

from .tactics import TacticalConfig, reliable_sample, uninterrupted


@dataclass(frozen=True)
class GraphConfig:
    min_confidence: float = 0.45
    max_edge_m: float = 30.0
    obstruction_m: float = 2.0
    coverage_m: float = 13.0
    velocity_window_s: float = 0.25
    min_ball_confidence: float = 0.75
    min_ball_frames: int = 5


@dataclass(frozen=True)
class BallEvidence:
    xy: tuple[float, float]
    confidence: float
    consecutive_frames: int
    supported_ground_projection: bool
    ambiguous: bool = False

    def eligible(self, config: GraphConfig) -> bool:
        return (self.supported_ground_projection and not self.ambiguous and
                self.confidence >= config.min_ball_confidence and
                self.consecutive_frames >= config.min_ball_frames and
                all(isfinite(value) for value in self.xy))


@dataclass(frozen=True)
class Node:
    track: int
    segment: int
    team: int
    xy: tuple[float, float]
    image_xy: tuple[float, float]
    confidence: float
    holdout_px: float
    velocity: tuple[float, float] | None = None


@dataclass(frozen=True)
class Edge:
    first: int
    second: int
    distance_m: float
    dx_m: float
    dy_m: float
    forward_m: float | None
    observation_confidence: float
    holdout_px: float
    relative_velocity_mps: tuple[float, float] | None
    defender_id: int | None
    clearance_m: float | None
    defender_segment_fraction: float | None
    defenders_within_coverage: int
    lane: str


@dataclass(frozen=True)
class GraphFrame:
    frame: int
    time_s: float
    calibrated: bool
    nodes: dict[int, Node]
    edges: dict[tuple[int, int], Edge]
    ball: BallEvidence | None


def segment_distance(point, start, end) -> tuple[float, float]:
    """Return distance to the closed 2D segment and position along it."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    qx, qy = point[0] - start[0], point[1] - start[1]
    square = dx * dx + dy * dy
    fraction = max(0.0, min(1.0, (qx * dx + qy * dy) / square)) if square else 0.0
    return hypot(qx - fraction * dx, qy - fraction * dy), fraction


def graph_frame(frame, time_s, calibrated, nodes, config, directions=None, ball=None) -> GraphFrame:
    if not calibrated:
        return GraphFrame(frame, time_s, False, {}, {}, None)
    players = {node.track: node for node in nodes
               if node.confidence >= config.min_confidence and all(map(isfinite, node.xy))}
    directions = directions or {}
    edges = {}
    for first, second in combinations(sorted(players.values(), key=lambda node: node.track), 2):
        if first.team != second.team:
            continue
        dx, dy = (b - a for a, b in zip(first.xy, second.xy, strict=True))
        distance = hypot(dx, dy)
        if not 0 < distance <= config.max_edge_m:
            continue
        opponents = sorted((*segment_distance(node.xy, first.xy, second.xy), node.track)
                           for node in players.values() if node.team != first.team)
        clearance, fraction, defender = opponents[0] if opponents else (None, None, None)
        nearby = sum(gap <= config.coverage_m for gap, _, _ in opponents)
        if clearance is not None and clearance <= config.obstruction_m:
            lane = "potentially_obstructed"
        elif nearby >= 2:
            lane = "candidate_open"
        else:
            lane = "unknown_defensive_coverage"
        relative = (tuple(b - a for a, b in zip(first.velocity, second.velocity, strict=True))
                    if first.velocity is not None and second.velocity is not None else None)
        direction = directions.get(first.team)
        edges[first.track, second.track] = Edge(
            first.track, second.track, distance, dx, dy,
            dx * direction if direction is not None else None, min(first.confidence, second.confidence),
            max(first.holdout_px, second.holdout_px), relative, defender, clearance, fraction, nearby, lane,
        )
    return GraphFrame(frame, time_s, True, players, edges, ball if ball and ball.eligible(config) else None)


def build_graphs(evidence, config: GraphConfig, quality: TacticalConfig, balls=None):
    """Yield one graph per source frame, including invalid frames as explicit breaks."""
    samples = defaultdict(list)
    histories = defaultdict(deque)
    balls = balls or {}
    for row in evidence.samples:
        if row.observed and reliable_sample(row, quality):
            samples[row.frame].append(row)
    for frame, time in sorted(evidence.clock.items()):
        nodes = []
        if not evidence.calibrated[frame]:
            histories.clear()
        else:
            for row in samples[frame]:
                observation = evidence.observed_boxes.get(frame, {}).get(row.track)
                if observation is None or float(observation["confidence"]) < config.min_confidence:
                    continue
                history = histories[row.track]
                if history and not uninterrupted(history[-1], row, quality):
                    history.clear()
                while history and row.time - history[0].time > config.velocity_window_s:
                    history.popleft()
                velocity = None
                if history and row.time - history[0].time >= 0.08:
                    elapsed = row.time - history[0].time
                    velocity = tuple((b - a) / elapsed for a, b in zip(history[0].xy, row.xy, strict=True))
                history.append(row)
                nodes.append(Node(row.track, row.segment, row.team, row.xy,
                                  (float(observation["ground_x_px"]), float(observation["ground_y_px"])),
                                  float(observation["confidence"]), row.error_px, velocity))
        yield graph_frame(frame, time, evidence.calibrated[frame], nodes, config,
                          quality.team_directions, balls.get(frame))
