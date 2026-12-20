"""Conservative, observation-backed possession and ball event candidates."""

from dataclasses import dataclass
from math import dist, hypot


@dataclass(frozen=True)
class Contact:
    track: int
    team: int
    foot: tuple[float, float]
    height_px: float
    xy_m: tuple[float, float] | None
    velocity_px: tuple[float, float] | None = None


@dataclass(frozen=True)
class Possession:
    frame: int
    state: str
    carrier: int | None = None
    team: int | None = None
    ground_xy_m: tuple[float, float] | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class BallEvent:
    kind: str
    start_frame: int
    end_frame: int
    team: int
    actor: int
    receiver: int | None
    distance_m: float


def contact_ranking(ball, ball_velocity, ground_xy, players):
    if ball.confidence is None or ball.confidence < 0.24:
        return []
    ranking = []
    for node in players:
        if node.height_px < 9:
            continue
        separation = dist(node.foot, ball.xy) / node.height_px
        field_gap = dist(ground_xy, node.xy_m) if ground_xy is not None and node.xy_m is not None else None
        if field_gap is not None and field_gap > 3.4:
            continue
        velocity_bonus = 0.0
        foot_limit = 0.96
        if ball_velocity is not None and node.velocity_px is not None:
            speed = hypot(*ball_velocity)
            relative = dist(ball_velocity, node.velocity_px)
            if relative > max(8.5, 0.17 * node.height_px) and speed > 0.13 * node.height_px:
                continue
            velocity_bonus = max(0.0, 0.13 - relative / max(20.0, node.height_px))
            if field_gap is not None and field_gap <= 2.5 and relative <= 4.5 and ball.confidence >= 0.35:
                foot_limit = 1.25
        if separation > foot_limit or ball.xy[1] < node.foot[1] - node.height_px * 0.34:
            continue
        score = (0.60 * (1 - separation / foot_limit) + 0.18 * ball.confidence + velocity_bonus +
                 (0.14 * (1 - field_gap / 3.4) if field_gap is not None else 0.0))
        ranking.append((score, -node.track, node))
    return sorted(ranking, reverse=True)


def possession_frames(balls, contacts, ground_proposals, scale=1.0):
    """Possession requires repeated, unambiguous contact evidence at a similar speed."""
    output = []
    pending, streak = None, 0
    last_support = -10_000
    previous = None
    last_contact = -10_000
    upward = 0
    flight_until = -1
    for ball in balls:
        frame = ball.frame
        proposal = ground_proposals.get(frame)
        if ball.state != "observed":
            output.append(Possession(frame, "unknown"))
            continue
        velocity = None
        if previous is not None and 0 < frame - previous.frame <= 3 and ball.segment == previous.segment:
            gap = frame - previous.frame
            velocity = tuple((b - a) / gap for a, b in zip(previous.xy, ball.xy, strict=True))
        previous = ball
        ranking = contact_ranking(ball, velocity, proposal, contacts.get(frame, ()))
        top = ranking[0] if ranking else None
        margin = top[0] - ranking[1][0] if len(ranking) > 1 else 1.0
        decision = top if top is not None and top[0] >= 0.32 and margin >= 0.14 else None
        if decision is not None:
            score, _, player = decision
            if pending != player.track or frame - last_support > 4:
                pending, streak = player.track, 0
            streak += 1
            last_support = frame
            if streak >= 4:
                last_contact = frame
                upward, flight_until = 0, -1
                ground = (proposal if proposal is not None and player.xy_m is not None and
                          dist(proposal, player.xy_m) <= 2.6 else None)
                output.append(Possession(frame, "likely_carrier", player.track, player.team,
                                          ground, min(float(score), 1.0)))
                continue
        if decision is None and velocity is not None and velocity[1] < -3.1 * scale and frame - last_contact <= 18:
            upward += 1
        else:
            upward = 0
        if upward >= 3:
            flight_until = frame + 7
        state = "likely_airborne" if decision is None and frame <= flight_until else "unknown"
        output.append(Possession(frame, state))
    for episode in control_episodes(output):
        if len(episode) < 4:
            for row in episode:
                output[row.frame] = Possession(row.frame, "unknown")
    return output


def control_episodes(possession, max_unknown=3):
    """Group supported evidence through short unknown gaps without assigning those frames."""
    episodes, current = [], []
    for row in possession:
        if row.carrier is None:
            continue
        if current and (row.carrier != current[-1].carrier or row.frame-current[-1].frame > max_unknown+1):
            episodes.append(current)
            current = []
        current.append(row)
    if current:
        episodes.append(current)
    return episodes


def infer_events(possession, balls, fps, directions):
    """Infer short carries and observed transfers between independently supported carriers."""
    episodes = [rows for rows in control_episodes(possession) if len(rows) >= 4]
    events = []
    for rows in episodes:
        usable = [row for row in rows if row.ground_xy_m is not None]
        if len(usable) < 10:
            continue
        first, last = usable[0], usable[-1]
        movement = dist(first.ground_xy_m, last.ground_xy_m)
        if (last.frame - first.frame >= 0.44 * fps and movement >= 3.0 and
                len(usable) / (last.frame-first.frame+1) >= 0.65):
            events.append(BallEvent("carry", first.frame, last.frame, first.team,
                                    first.carrier, None, movement))
    for left, right in zip(episodes, episodes[1:]):
        sender, receiver = left[-1], right[0]
        gap = receiver.frame - sender.frame
        if (sender.team != receiver.team or sender.carrier == receiver.carrier or
                not 0.12 * fps <= gap <= 1.6 * fps or not sender.ground_xy_m or not receiver.ground_xy_m):
            continue
        flight = balls[sender.frame:receiver.frame + 1]
        observed = [point for point in flight if point.state == "observed"]
        if len(observed) / len(flight) < 0.80 or len({point.segment for point in observed}) != 1:
            continue
        length = dist(sender.ground_xy_m, receiver.ground_xy_m)
        if length < 4.5:
            continue
        direction = directions.get(sender.team)
        incoming = (receiver.ground_xy_m[0] <= 16.5 if direction == -1 else
                    receiver.ground_xy_m[0] >= 88.5 if direction == 1 else False)
        near_box = incoming and 13.84 <= receiver.ground_xy_m[1] <= 54.16
        wide = sender.ground_xy_m[1] < 14 or sender.ground_xy_m[1] > 54
        air = any(row.state == "likely_airborne" for row in possession[sender.frame:receiver.frame + 1])
        # A faster uncontrolled transition without an observed receiver remains unclassified.
        kind = "cross_candidate" if wide and near_box and air else "pass_candidate"
        events.append(BallEvent(kind, sender.frame, receiver.frame, sender.team, sender.carrier,
                                receiver.carrier, length))
    return sorted(events, key=lambda row: (row.start_frame, row.end_frame))
