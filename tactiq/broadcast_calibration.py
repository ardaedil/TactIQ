"""Shot-local field registration from image landmarks and short optical-flow bridges."""

from dataclasses import dataclass

import cv2
import numpy as np


def transform(matrix, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    lifted = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return lifted[:, :2] / lifted[:, 2:]


@dataclass(frozen=True)
class CameraPose:
    focal_px: float
    rotation: np.ndarray
    center_m: np.ndarray


@dataclass(frozen=True)
class CameraFit:
    pitch_to_image: np.ndarray | None = None
    quality: float = 0.0
    method: str = "unavailable"
    reason: str = ""
    inliers: int = 0
    age: int = 0
    median_px: float | None = None
    pose: CameraPose | None = None

    def project_feet(self, pixels, size_m=(105.0, 68.0)):
        if self.pitch_to_image is None:
            return np.full((len(pixels), 2), np.nan)
        pitch = transform(np.linalg.inv(self.pitch_to_image), pixels)
        valid = np.isfinite(pitch).all(axis=1) & (pitch >= 0).all(axis=1) & (pitch <= size_m).all(axis=1)
        pitch[~valid] = np.nan
        return pitch


def planar_pose(matrix, shape, focal_px=None):
    """Recover a pinhole pose assuming square pixels and centered principal point."""
    height, width = shape[:2]
    center = np.array([width / 2.0, height / 2.0])
    a, b = matrix.T[:2]
    a0, b0 = a[:2] - center * a[2], b[:2] - center * b[2]
    if focal_px is None:
        left = np.array([a0 @ b0, a0 @ a0 - b0 @ b0])
        right = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        denominator = left @ left
        if denominator <= np.finfo(float).eps:
            return None
        inverse_f2 = (left @ right) / denominator
        if inverse_f2 <= 0:
            return None
        focal_px = float(inverse_f2 ** -0.5)
    if not 0.3 * width < focal_px < 12 * width:
        return None
    intrinsics = np.array([[focal_px, 0, center[0]], [0, focal_px, center[1]], [0, 0, 1]])
    a, b, t = np.linalg.solve(intrinsics, matrix).T
    scale = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
    if scale < 1e-12 or abs(a @ b) > 0.12 * scale ** 2 or abs(np.linalg.norm(a) - np.linalg.norm(b)) > 0.12 * scale:
        return None
    if abs(t[2]) < 1e-12:
        return None
    scale = np.copysign(scale, t[2])
    a, b, t = a / scale, b / scale, t / scale
    u, _, vh = np.linalg.svd(np.column_stack((a, b, np.cross(a, b))))
    rotation = u @ vh
    position = -rotation.T @ t
    return CameraPose(focal_px, rotation, position)


def landmark_fit(object_xy, image_xy, shape):
    """Estimate field-to-image H from observed pitch intersections in meters."""
    field = np.asarray(object_xy, np.float64).reshape(-1, 2)
    pixels = np.asarray(image_xy, np.float64).reshape(-1, 2)
    height, width = shape[:2]
    valid = np.isfinite(field).all(axis=1) & np.isfinite(pixels).all(axis=1)
    valid &= (pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1)
    field, pixels = field[valid], pixels[valid]
    if len(field) < 4:
        return CameraFit(reason="too_few_landmarks")
    threshold = max(2.0, np.hypot(width, height) * 0.004)
    matrix, mask = cv2.findHomography(field, pixels, cv2.RANSAC, threshold)
    if matrix is None or mask is None:
        return CameraFit(reason="degenerate_landmarks")
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    spread = cv2.contourArea(cv2.convexHull(pixels[inliers].astype(np.float32))) / (width * height) if count else 0
    if count < max(4, np.ceil(len(pixels) * 0.6)) or spread < 0.002:
        return CameraFit(reason="insufficient_landmark_support", inliers=count)
    error = float(np.median(np.linalg.norm(transform(matrix, field[inliers]) - pixels[inliers], axis=1)))
    if not np.isfinite(error) or np.linalg.cond(matrix) > 1e8:
        return CameraFit(reason="unstable_transform", inliers=count)
    quality = float((count / len(pixels)) * min(1, count / 7) * min(1, spread / 0.015)
                    * (1 - 0.5 * min(error / threshold, 1)))
    return CameraFit(matrix, quality, "landmarks", inliers=count, median_px=error, pose=planar_pose(matrix, shape))


def image_motion(previous, current):
    """Estimate a robust global homography using forward/backward checked features."""
    corners = cv2.goodFeaturesToTrack(previous, 250, 0.015, 8)
    if corners is None or len(corners) < 10:
        return None, 0
    kwargs = {"winSize": (25, 25), "maxLevel": 3}
    new, good, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None, **kwargs)
    if new is None:
        return None, 0
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None, **kwargs)
    if back is None:
        return None, 0
    keep = good.ravel().astype(bool) & reverse.ravel().astype(bool)
    keep &= np.linalg.norm((back - corners).reshape(-1, 2), axis=1) < 1.6
    source, target = corners[keep, 0], new[keep, 0]
    if len(source) < 10:
        return None, 0
    warp, mask = cv2.findHomography(source, target, cv2.RANSAC, 2.5)
    if warp is None or mask is None:
        return None, 0
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    area = cv2.contourArea(cv2.convexHull(source[inliers])) if count else 0
    if count < max(10, len(source) * 0.6) or area < previous.size * 0.04:
        return None, 0
    height, width = previous.shape
    probe = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    shift = np.linalg.norm(transform(warp, probe) - probe, axis=1)
    if not np.isfinite(shift).all() or max(shift) > 0.20 * np.hypot(width, height):
        return None, 0
    return warp, count


class DynamicCalibrator:
    def __init__(self, max_bridge=5):
        self.max_bridge = max_bridge
        self.reset()

    def reset(self):
        self.previous = None
        self.fit = CameraFit(reason="new_shot")
        self.motion = None

    def update(self, frame, field_xy=(), image_xy=(), *, cut=False, observation=None):
        if cut:
            self.reset()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.previous is not None and self.previous.shape != gray.shape:
            self.reset()
        motion, count = image_motion(self.previous, gray) if self.previous is not None else (None, 0)
        self.motion = motion
        self.previous = gray
        measured = observation if observation is not None else landmark_fit(field_xy, image_xy, gray.shape)
        if measured.pitch_to_image is not None:
            self.fit = measured
        elif motion is not None and self.fit.pitch_to_image is not None and self.fit.age < self.max_bridge:
            matrix = motion @ self.fit.pitch_to_image
            self.fit = CameraFit(matrix, self.fit.quality * 0.82, "optical_flow", measured.reason, count,
                                 self.fit.age + 1, pose=planar_pose(matrix, gray.shape))
        else:
            self.fit = measured
        return self.fit
