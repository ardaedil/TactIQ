"""Explainable movement detection over exported, calibrated player samples."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TacticalConfig:
    team_directions: dict[int, int | None] = field(default_factory=dict)
    direction_evidence: str = ""
    min_track_duration_s: float = 2.0
    min_observed_fraction: float = 0.86
    max_interpolation_gap_s: float = 0.17
    max_invalid_calibration_fraction: float = 0.10
    max_holdout_median_px: float = 16.0
    min_forward_m: float = 10.5
    min_event_duration_s: float = 1.35
    max_search_window_s: float = 3.5
    max_merged_window_s: float = 5.0
    min_mean_speed_mps: float = 3.2
    max_step_speed_mps: float = 12.5
    min_alignment: float = 0.70
    min_forward_consistency: float = 0.83
    min_event_score: float = 0.76
    occlusion_iou_min: float = 0.30
    occlusion_foot_gap_ratio_max: float = 0.23
    overlap_min_behind_m: float = 2.5
    overlap_min_ahead_m: float = 2.0
    overlap_min_outside_m: float = 3.0
    overlap_max_outside_m: float = 13.0
    overlap_min_outside_duration_s: float = 0.45
    min_shape_players: int = 5
    shape_reference_s: float = 0.50
    min_shared_fraction: float = 0.75
    opportunity_radius_m: float = 15.0
    opportunity_min_clearance_m: float = 6.5
    opportunity_min_hull_margin_m: float = 2.0
    opportunity_max_nearby_opponents: int = 2

    def __post_init__(self):
        if any(value is not None and (type(value) is not int or value not in (-1, 1))
               for value in self.team_directions.values()):
            raise ValueError("Team directions must be -1, +1, or null.")
        fractions = (self.min_observed_fraction, self.max_invalid_calibration_fraction,
                     self.min_alignment, self.min_forward_consistency, self.min_event_score,
                     self.min_shared_fraction, self.occlusion_iou_min, self.occlusion_foot_gap_ratio_max)
        if not all(0 <= value <= 1 for value in fractions):
            raise ValueError("Coverage, alignment and score thresholds must be between 0 and 1.")
        nonnegative = (self.max_interpolation_gap_s, self.opportunity_min_hull_margin_m,
                       self.opportunity_max_nearby_opponents)
        if not all(np.isfinite(value) and value >= 0 for value in nonnegative):
            raise ValueError("Gap and spacing limits must be finite and nonnegative.")
        positive = (self.min_track_duration_s, self.max_holdout_median_px, self.min_forward_m,
                    self.min_event_duration_s, self.max_search_window_s, self.max_merged_window_s,
                    self.min_mean_speed_mps, self.max_step_speed_mps, self.overlap_min_behind_m,
                    self.overlap_min_ahead_m, self.overlap_min_outside_m, self.overlap_max_outside_m,
                    self.overlap_min_outside_duration_s, self.shape_reference_s,
                    self.opportunity_radius_m, self.opportunity_min_clearance_m)
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Duration, movement and calibration thresholds must be finite and positive.")
        if not self.min_event_duration_s <= self.max_search_window_s <= self.max_merged_window_s:
            raise ValueError("Event windows must increase from minimum to search to merged duration.")
        if self.min_shape_players < 3 or self.overlap_min_outside_m > self.overlap_max_outside_m:
            raise ValueError("Shape needs at least three players and overlap bounds must be ordered.")


@dataclass(frozen=True)
class Sample:
    frame: int
    time: float
    track: int
    team: int | None
    xy: tuple[float, float] | None
    segment: int | None
    status: str
    calibrated: bool
    error_px: float | None
    outfield: bool = True
    flagged: bool = False
    identity_risk: bool = False

    @property
    def observed(self) -> bool:
        return self.status == "observed"


@dataclass(frozen=True)
class Event:
    event_type: str
    team_id: int
    track_id: int
    teammate_id: int | None
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    attacking_direction: int
    forward_m: float
    distance_m: float
    duration_s: float
    mean_speed_mps: float
    peak_speed_mps: float
    alignment: float
    forward_consistency: float
    observed_fraction: float
    invalid_calibration_fraction: float
    median_holdout_error_px: float
    score: float
    crossing_s: float | None = None
    start_behind_m: float | None = None
    finish_ahead_m: float | None = None
    outside_separation_m: float | None = None


def reliable_sample(row: Sample, config: TacticalConfig) -> bool:
    if (not row.outfield or row.team is None or row.xy is None or row.segment is None or
            row.flagged or row.identity_risk):
        return False
    if row.observed:
        return row.calibrated and row.error_px is not None and row.error_px <= config.max_holdout_median_px
    return row.status == "interpolated"


def uninterrupted(first: Sample, second: Sample, config: TacticalConfig) -> bool:
    return (first.segment == second.segment and first.team == second.team and
            second.frame == first.frame + 1 and 0 < second.time - first.time <= 0.15 and
            np.hypot(second.xy[0] - first.xy[0], second.xy[1] - first.xy[1])
            <= 0.55 + config.max_step_speed_mps * (second.time - first.time))


def observed_chunks(rows: list[Sample], config: TacticalConfig) -> list[list[Sample]]:
    """Bridge only bounded interpolated rows within the same Phase 2 segment."""
    chunks, current, pending = [], [], []
    for row in rows:
        if not reliable_sample(row, config):
            if current:
                chunks.append(current)
            current, pending = [], []
            continue
        previous = pending[-1] if pending else current[-1] if current else None
        if previous is not None and not uninterrupted(previous, row, config):
            chunks.append(current)
            current, pending = [], []
        if not row.observed:
            if current:
                pending.append(row)
            continue
        if pending and row.time - current[-1].time > config.max_interpolation_gap_s + 1e-9:
            chunks.append(current)
            current, pending = [], []
        current.extend(pending)
        current.append(row)
        pending = []
    if current:
        chunks.append(current)
    return chunks


class RunWindows:
    """Prefix sums reduce kinematics and coverage checks to constant work per window."""

    def __init__(self, rows: list[Sample], direction: int, config: TacticalConfig):
        self.rows, self.direction, self.config = rows, direction, config
        self.time = np.array([row.time for row in rows])
        self.position = np.array([row.xy for row in rows])
        self.observed = np.array([row.observed for row in rows])
        self.errors = np.array([row.error_px if row.observed else np.nan for row in rows])
        lengths = np.linalg.norm(np.diff(self.position, axis=0), axis=1)
        forward_steps = direction * np.diff(self.position[:, 0])
        self.distance = np.r_[0, np.cumsum(lengths)]
        self.peak_end = np.searchsorted(self.time, self.time + 0.18 - 1e-9)
        self.local_speed = np.zeros(len(rows))
        local_start = np.flatnonzero(self.peak_end < len(rows))
        local_stop = self.peak_end[local_start]
        self.local_speed[local_start] = ((self.distance[local_stop] - self.distance[local_start]) /
                                         (self.time[local_stop] - self.time[local_start]))
        self.progress = np.r_[0, np.cumsum(np.maximum(forward_steps, 0))]
        self.longitudinal_path = np.r_[0, np.cumsum(np.abs(forward_steps))]
        self.observed_count = np.r_[0, np.cumsum(self.observed)]
        self.invalid_count = np.r_[0, np.cumsum([not row.calibrated for row in rows])]

    def evaluate(self, start: int, end: int, max_duration: float) -> Event | None:
        cfg = self.config
        duration = float(self.time[end] - self.time[start])
        if not cfg.min_event_duration_s <= duration <= max_duration:
            return None
        forward = float(self.direction * (self.position[end, 0] - self.position[start, 0]))
        if forward < cfg.min_forward_m or forward / duration > cfg.max_step_speed_mps:
            return None
        distance = float(self.distance[end] - self.distance[start])
        mean_speed = distance / duration
        alignment = min(1.0, forward / distance)
        consistency = float((self.progress[end] - self.progress[start]) /
                            (self.longitudinal_path[end] - self.longitudinal_path[start]))
        size = end - start + 1
        coverage = float((self.observed_count[end + 1] - self.observed_count[start]) / size)
        invalid = float((self.invalid_count[end + 1] - self.invalid_count[start]) / size)
        if (mean_speed < cfg.min_mean_speed_mps or mean_speed > cfg.max_step_speed_mps or
                alignment < cfg.min_alignment or consistency < cfg.min_forward_consistency or
                coverage < cfg.min_observed_fraction or invalid > cfg.max_invalid_calibration_fraction):
            return None
        local_speed = self.local_speed[start:end][self.peak_end[start:end] <= end]
        peak_speed = float(local_speed.max()) if len(local_speed) else mean_speed
        if peak_speed > cfg.max_step_speed_mps:
            return None
        median_error = float(np.nanmedian(self.errors[start:end + 1]))
        score = (0.30 * coverage + 0.25 * alignment + 0.20 * consistency +
                 0.15 * min(1, forward / (1.5 * cfg.min_forward_m)) +
                 0.10 * (1 - median_error / cfg.max_holdout_median_px))
        if score < cfg.min_event_score:
            return None
        a, b = self.rows[start], self.rows[end]
        return Event(
            "forward_run", a.team, a.track, None, a.frame, b.frame, a.time, b.time,
            self.direction, forward, distance, duration, mean_speed,
            peak_speed, alignment, consistency, coverage, invalid,
            median_error, score,
        )

    def search(self) -> list[Event]:
        observed = np.flatnonzero(self.observed)
        # Sample observed endpoints roughly every tenth of a second and keep the final one.
        ends = [int(observed[0])]
        for endpoint in observed[1:]:
            if self.time[endpoint] - self.time[ends[-1]] >= 0.095:
                ends.append(int(endpoint))
        if ends[-1] != observed[-1]:
            ends.append(int(observed[-1]))
        windows: list[tuple[int, int, Event]] = []
        for start in ends:
            for end in ends:
                dt = self.time[end] - self.time[start]
                if dt < self.config.min_event_duration_s:
                    continue
                if dt > self.config.max_search_window_s:
                    break
                event = self.evaluate(start, end, self.config.max_search_window_s)
                if event is not None:
                    windows.append((start, end, event))

        merged: list[tuple[int, int, Event]] = []
        for start, end, event in windows:
            if not merged or start >= merged[-1][1]:
                merged.append((start, end, event))
                continue
            a, b, previous = merged[-1]
            if end <= b:
                continue
            union = self.evaluate(a, end, self.config.max_merged_window_s)
            if union is not None:
                merged[-1] = (a, end, union)
            elif event.score * event.forward_m > previous.score * previous.forward_m:
                merged[-1] = (start, end, event)
        return [event for _, _, event in merged]


def detect_forward_runs(samples: list[Sample], config: TacticalConfig) -> list[Event]:
    by_track = defaultdict(list)
    for row in samples:
        by_track[row.track].append(row)
    events = []
    for rows in by_track.values():
        rows.sort(key=lambda row: row.frame)
        if rows[-1].time - rows[0].time < config.min_track_duration_s:
            continue
        for chunk in observed_chunks(rows, config):
            direction = config.team_directions.get(chunk[0].team)
            if direction is not None and chunk[-1].time - chunk[0].time >= config.min_event_duration_s:
                events.extend(RunWindows(chunk, direction, config).search())
    return sorted(events, key=lambda event: (event.start_frame, event.track_id))


def detect_overlaps(samples: list[Sample], runs: list[Event], config: TacticalConfig,
                    pitch_width: float) -> list[Event]:
    by_track = defaultdict(dict)
    for row in samples:
        if reliable_sample(row, config) and row.observed:
            by_track[row.track][row.frame] = row
    overlaps = []
    for run in runs:
        runner = by_track[run.track_id]
        for identity, other in by_track.items():
            if identity == run.track_id:
                continue
            frames = sorted(set(runner) & set(other) & set(range(run.start_frame, run.end_frame + 1)))
            pairs = [(runner[i], other[i]) for i in frames if other[i].team == run.team_id]
            if len(pairs) / (run.end_frame - run.start_frame + 1) < config.min_observed_fraction:
                continue
            if len(pairs) < 2:
                continue
            a, b = zip(*pairs, strict=True)
            t = np.array([row.time for row in a])
            if (t[0] - run.start_s > 0.12 or run.end_s - t[-1] > 0.12 or
                    np.diff(t).max() > config.max_interpolation_gap_s + 1e-9 or
                    len({row.segment for row in b}) != 1):
                continue
            ax, ay = np.array([row.xy for row in a]).T
            bx, by = np.array([row.xy for row in b]).T
            lead = run.attacking_direction * (ax - bx)
            if (lead[0] > -config.overlap_min_behind_m or lead[-1] < config.overlap_min_ahead_m or
                    abs(ay[0] - by[0]) > config.overlap_max_outside_m or
                    run.attacking_direction * (bx[-1] - bx[0]) < -2.0):
                continue
            crossing = int(np.flatnonzero(lead >= 0)[0])
            side = -1 if by[crossing] < pitch_width / 2 else 1
            outside = side * (ay - by)
            crossing_side = (outside >= config.overlap_min_outside_m) & (outside <= config.overlap_max_outside_m)
            if not crossing_side[crossing] or not (lead[crossing:] >= -0.75).all():
                continue
            left = crossing
            right = crossing
            while left and crossing_side[left - 1]:
                left -= 1
            while right + 1 < len(t) and crossing_side[right + 1]:
                right += 1
            if t[right] - t[left] < config.overlap_min_outside_duration_s or t[right] - t[crossing] < 0.15:
                continue
            data = vars(run) | {
                "event_type": "overlap_candidate", "teammate_id": identity, "crossing_s": float(t[crossing]),
                "start_behind_m": float(-lead[0]), "finish_ahead_m": float(lead[-1]),
                "outside_separation_m": float(outside[crossing]),
                "score": min(run.score, len(pairs) / (run.end_frame - run.start_frame + 1)),
            }
            if data["score"] >= config.min_event_score:
                overlaps.append(Event(**data))
    return sorted(overlaps, key=lambda event: (event.start_frame, event.track_id, event.teammate_id))
