"""Compose a synchronized broadcast view and top-down pitch."""

from collections import defaultdict, deque
import os
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sports.annotators.soccer import draw_pitch
import supervision as sv

from .calibration import PITCH

if TYPE_CHECKING:
    from .pipeline import FrameAnalysis

CANVAS = (1920, 1080)
BROADCAST = (64, 220, 1152, 648)
PITCH_ORIGIN = (1264, 236)
PITCH_SCALE = 0.046
PITCH_MARGIN = 13
TEAM_COLORS = ((130, 234, 77), (92, 147, 255))  # BGR: mint and coral
OFFICIAL = (185, 190, 196)
NEUTRAL = (153, 146, 145)
BALL_COLOR = (96, 224, 251)
PAPER = (232, 241, 233)
MUTED = (144, 161, 151)
LINE = (48, 58, 54)
BACKGROUND = (18, 22, 20)


def font(size: int, bold: bool = False):
    windows = Path(os.environ.get("WINDIR", os.devnull)) / "Fonts"
    names = [windows / ("segoeuib.ttf" if bold else "segoeui.ttf"),
             "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def caption(canvas: np.ndarray, value: str, position: tuple[int, int],
            color: tuple[int, int, int] = MUTED, size: float = 0.59) -> None:
    cv2.putText(canvas, value, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def layout(pitch: np.ndarray, source_label: str, trajectory_review: bool = False) -> np.ndarray:
    image = Image.new("RGB", CANVAS, BACKGROUND[::-1])
    ui = ImageDraw.Draw(image)

    def label(x, y, value, size, color=PAPER, bold=False):
        ui.text((x, y), value, font=font(size, bold), fill=color[::-1])

    ui.rounded_rectangle((64, 45, 123, 104), 12, fill=TEAM_COLORS[0][::-1])
    ui.line((80, 65, 107, 65), fill=BACKGROUND[::-1], width=4)
    ui.line((93, 65, 93, 88), fill=BACKGROUND[::-1], width=4)
    label(140, 41, "TactIQ", 48, bold=True)
    label(65, 117, "Soccer tactical intelligence", 25, MUTED)
    ui.rounded_rectangle((1669, 57, 1855, 99), 9, outline=LINE[::-1], width=2)
    label(1687, 66, "PHASE 02   /   REVIEW" if trajectory_review else
          "PHASE 01   /   BASELINE", 14, TEAM_COLORS[0], True)
    ui.line((64, 165, 1856, 165), fill=LINE[::-1], width=2)
    label(64, 181, "Broadcast tracking", 22, bold=True)
    label(1240, 181, "Reconstructed pitch", 22, bold=True)
    ui.rounded_rectangle((1240, 220, 1855, 868), 15, fill=(22, 29, 26))
    image.paste(Image.fromarray(cv2.cvtColor(pitch, cv2.COLOR_BGR2RGB)), PITCH_ORIGIN)
    for x, color, title in [(1268, TEAM_COLORS[0], "Team A"), (1388, TEAM_COLORS[1], "Team B"),
                            (1508, OFFICIAL, "Referee"), (1643, NEUTRAL, "Keeper / unassigned")]:
        ui.ellipse((x, 603, x + 11, 614), fill=color[::-1])
        label(x + 19, 595, title, 17, MUTED)
    ui.line((1266, 650, 1829, 650), fill=LINE[::-1], width=2)
    label(1267, 673, "PITCH FIT", 14, MUTED, True)
    label(1460, 673, "MAPPED PEOPLE", 14, MUTED, True)
    label(1673, 673, "BALL CANDIDATE", 14, MUTED, True)
    ui.line((1266, 758, 1829, 758), fill=LINE[::-1], width=2)
    if trajectory_review:
        label(1267, 779, "Solid markers are observed. Rings are estimated.", 18, MUTED)
        label(1267, 809, "Ball association uses image coordinates.", 18, MUTED)
    else:
        label(1267, 779, "Pitch traces use detected positions only.", 19, MUTED)
        label(1267, 809, "Track IDs are assigned by the tracker.", 19, MUTED)
    label(65, 969, f"Source footage  /  {source_label}", 18, MUTED)
    label(1505, 969, "YOLOv8  /  ByteTrack  /  SigLIP", 18, MUTED)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


class ReplayRenderer:
    def __init__(self, teams: dict[int, int], fps: float, frame_count: int, source_label: str,
                 trajectory_review: bool = False):
        self.teams = teams
        self.fps = fps
        self.frame_count = frame_count
        self.trails = defaultdict(lambda: deque(maxlen=max(2, round(fps * 0.75))))
        pitch = draw_pitch(
            PITCH, padding=PITCH_MARGIN, scale=PITCH_SCALE, point_radius=3, line_thickness=2,
            background_color=sv.Color.from_hex("#1B3027"),
            line_color=sv.Color.from_hex("#587566"),
        )
        self.background = layout(pitch, source_label, trajectory_review)
        self.trajectory_review = trajectory_review

    def person_color(self, identity: int, class_id: int) -> tuple[int, int, int]:
        team = self.teams.get(identity)
        if class_id == 2 and team is not None:
            return TEAM_COLORS[team]
        return OFFICIAL if class_id == 3 else NEUTRAL

    def pitch_positions(self, item: "FrameAnalysis", index: int):
        for pitch, identity, class_id in zip(
            item.pitch_xy, item.people.tracker_id, item.people.class_id, strict=True,
        ):
            yield int(identity), int(class_id), pitch, False, 0

    def frame_time(self, index: int) -> float:
        return index / self.fps

    def render(self, image: np.ndarray, item: "FrameAnalysis", index: int) -> np.ndarray:
        canvas = self.background.copy()
        x, y, width, height = BROADCAST
        fit = min(width / image.shape[1], height / image.shape[0])
        frame = cv2.resize(image, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
        frame_h, frame_w = frame.shape[:2]
        x += (width - frame_w) // 2
        y += (height - frame_h) // 2
        canvas[y:y + frame_h, x:x + frame_w] = frame
        camera = canvas[y:y + frame_h, x:x + frame_w]
        anchors = item.people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        for anchor, box, tracker_id, class_id in zip(
            anchors, item.people.xyxy, item.people.tracker_id,
            item.people.class_id, strict=True,
        ):
            identity = int(tracker_id)
            color = self.person_color(identity, class_id)
            center = tuple(np.rint(anchor * fit).astype(int))
            radius = int(np.clip((box[2] - box[0]) * fit * 0.62, 6, 24))
            cv2.ellipse(camera, center, (radius, 4), 0, 0, 360, BACKGROUND, 4, cv2.LINE_AA)
            cv2.ellipse(camera, center, (radius, 4), 0, 0, 360, color, 2, cv2.LINE_AA)
            tag = str(identity)
            left, top = center[0] - (6 + len(tag) * 4), center[1] + 7
            cv2.rectangle(camera, (left, top), (center[0] * 2 - left, top + 17), BACKGROUND, -1)
            caption(camera, tag, (left + 4, top + 13), color, 0.44)

        points = []
        for identity, class_id, pitch, estimated, segment in self.pitch_positions(item, index):
            if not np.isfinite(pitch).all():
                self.trails.pop(identity, None)
                continue
            color = self.person_color(identity, class_id)
            pitch_xy = tuple(np.rint(pitch * PITCH_SCALE + PITCH_MARGIN + PITCH_ORIGIN).astype(int))
            trail = self.trails[identity]
            if trail and (trail[-1][0] != index - 1 or trail[-1][2] != segment):
                trail.clear()
            trail.append((index, pitch_xy, segment, estimated))
            if len(trail) > 1:
                trail_color = tuple(int(value * 0.55) for value in color)
                for first, second in zip(trail, list(trail)[1:]):
                    if first[3] or second[3]:
                        continue
                    cv2.line(canvas, first[1], second[1], trail_color, 2, cv2.LINE_AA)
            points.append((pitch_xy, color, str(identity), estimated))

        for (px, py), color, tag, estimated in points:
            cv2.circle(canvas, (px, py), 7, BACKGROUND, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 5, color, 1 if estimated else -1, cv2.LINE_AA)
            caption(canvas, tag, (px + 8, py + 4), PAPER, 0.38)
        if item.ball_confidence is not None:
            center = tuple(np.rint(item.ball_xy[0] * fit).astype(int))
            cv2.circle(camera, center, 9, BACKGROUND, 4, cv2.LINE_AA)
            cv2.circle(camera, center, 9, BALL_COLOR, 2, cv2.LINE_AA)

        if item.inliers:
            caption(canvas, f"{item.inliers} landmarks", (1267, 729), PAPER, 0.69)
            caption(canvas, str(len(points)), (1460, 729), PAPER, 0.69)
        else:
            caption(canvas, "Unavailable", (1267, 729), BALL_COLOR, 0.69)
            caption(canvas, str(len(points)) if points else "--", (1460, 729), MUTED, 0.69)
        ball_status = "Unavailable"
        if item.ball_confidence is not None:
            ball_status = "Associated" if self.trajectory_review else "Detected"
        caption(canvas, ball_status, (1673, 729), PAPER if item.ball_confidence is not None else MUTED, 0.69)

        progress = (index + 1) / self.frame_count
        cv2.line(canvas, (64, 909), (1855, 909), LINE, 3, cv2.LINE_AA)
        cv2.line(canvas, (64, 909), (64 + round(1791 * progress), 909), TEAM_COLORS[0], 3, cv2.LINE_AA)
        caption(canvas, f"{self.frame_time(index):05.2f} s", (64, 941), PAPER)
        caption(canvas, f"{self.frame_count / self.fps:.2f} s", (1780, 941))
        return canvas


def write_replay(clip: Path, output: Path, info: sv.VideoInfo,
                 frames: list["FrameAnalysis"], renderer: ReplayRenderer) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.stem + ".partial.mp4")
    command = [
        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "bgr24", "-video_size", f"{CANVAS[0]}x{CANVAS[1]}",
        "-framerate", str(info.fps), "-i", "pipe:0", "-an", "-vf", "fps=30",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(pending),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin:
                    for index, (frame, analysis) in enumerate(zip(
                        sv.get_video_frames_generator(clip), frames, strict=True,
                    )):
                        encoder.stdin.write(renderer.render(frame, analysis, index).tobytes())
            except BrokenPipeError:
                raise RuntimeError("FFmpeg stopped writing the replay. See its error above.") from None
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the replay.")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
