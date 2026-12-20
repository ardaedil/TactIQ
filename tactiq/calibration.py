"""Match Roboflow's pitch keypoints to its reference pitch for each frame."""

from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

PITCH = SoccerPitchConfiguration()
PITCH_VERTICES = np.asarray(PITCH.vertices, dtype=np.float32)


@dataclass
class PitchFit:
    view: ViewTransformer | None = None
    reason: str = "no_keypoints"
    candidates: int = 0
    inliers: int = 0
    image_inliers: np.ndarray | None = None
    pitch_inliers: np.ndarray | None = None


def fit_pitch(keypoints: sv.KeyPoints, frame_shape: tuple[int, ...]) -> PitchFit:
    fit = PitchFit()
    if len(keypoints.xy) == 0 or keypoints.xy.shape[1] != len(PITCH.vertices):
        return fit
    image_xy = keypoints.xy[0]
    usable = np.isfinite(image_xy).all(axis=1) & (image_xy > 1).all(axis=1)
    if keypoints.confidence is not None:
        usable &= keypoints.confidence[0] >= 0.7
    fit.candidates = int(usable.sum())
    if fit.candidates < 4:
        fit.reason = "too_few_confident_landmarks"
        return fit

    # Fit in the image direction so the inlier threshold is measured in pixels.
    source = image_xy[usable]
    field = PITCH_VERTICES[usable]
    height, width = frame_shape[:2]
    pixel_threshold = max(width, height) / 160
    _, mask = cv2.findHomography(field, source, cv2.RANSAC, pixel_threshold)
    fit.inliers = int(mask.sum()) if mask is not None else 0
    if fit.inliers < max(4, np.ceil(len(source) * 0.6)):
        fit.reason = "insufficient_ransac_consensus"
        return fit
    inliers = mask.ravel().astype(bool)
    # Near-collinear image points leave the mapping away from those lines unstable.
    if cv2.contourArea(cv2.convexHull(source[inliers])) < width * height * 0.001:
        fit.reason = "landmarks_too_concentrated"
        return fit
    try:
        fit.view = ViewTransformer(source[inliers], field[inliers])
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        fit.reason = "singular_transform"
        return fit
    fit.image_inliers = source[inliers]
    fit.pitch_inliers = field[inliers]
    fit.reason = "accepted"
    return fit


def estimate_view(
    keypoints: sv.KeyPoints, frame_shape: tuple[int, ...]
) -> tuple[ViewTransformer | None, int]:
    fit = fit_pitch(keypoints, frame_shape)
    return fit.view, fit.inliers if fit.view is not None else 0


def reprojection_errors(matrix: np.ndarray, pitch: np.ndarray, image: np.ndarray) -> np.ndarray:
    return np.linalg.norm(cv2.perspectiveTransform(pitch[None], matrix)[0] - image, axis=1)


def audit_pitch(fit: PitchFit, frame_shape: tuple[int, ...],
                refits: list[np.ndarray] | None = None) -> dict:
    """Validate held-out landmarks where a refit retains broad spatial support."""
    result = {
        "baseline_valid": fit.view is not None, "valid": False, "reason": fit.reason,
        "landmark_candidates": fit.candidates, "inliers": fit.inliers,
        "fit_rmse_px": None, "holdout_count": 0, "holdout_median_px": None, "holdout_p90_px": None,
        "extrapolative_holdout_count": 0, "extrapolative_holdout_max_px": None,
    }
    if fit.view is None:
        return result

    image, pitch = fit.image_inliers, fit.pitch_inliers
    fit_error = reprojection_errors(np.linalg.inv(fit.view.m), pitch, image)
    result["fit_rmse_px"] = float(np.sqrt(np.mean(fit_error ** 2)))
    errors, extrapolated = [], []
    hull_area = cv2.contourArea(cv2.convexHull(image))
    for index in range(len(image)) if len(image) >= 5 else ():
        keep = np.arange(len(image)) != index
        try:
            # The existing rank check applies to the image-direction fit as well.
            model = ViewTransformer(pitch[keep], image[keep])
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        error = reprojection_errors(model.m, pitch[index:index + 1], image[index:index + 1])[0]
        if not np.isfinite(error):
            continue
        if cv2.contourArea(cv2.convexHull(image[keep])) < 0.70 * hull_area:
            extrapolated.append(float(error))
        else:
            errors.append(float(error))
            if refits is not None:
                refits.append(np.linalg.inv(model.m))
    result["holdout_count"] = len(errors)
    result["extrapolative_holdout_count"] = len(extrapolated)
    result["extrapolative_holdout_max_px"] = max(extrapolated, default=None)
    if len(errors) < 4:
        result["reason"] = "insufficient_held_out_landmarks"
        return result
    result["holdout_median_px"], result["holdout_p90_px"] = map(float, np.percentile(errors, [50, 90]))
    scale = max(frame_shape[:2]) / 1920
    if result["holdout_median_px"] > 20 * scale or result["holdout_p90_px"] > 90 * scale:
        result["reason"] = "high_held_out_reprojection_error"
        return result
    result["valid"] = True
    return result


def audit_projections(fit: PitchFit, quality: dict, refits: list[np.ndarray],
                      feet: np.ndarray, raw: np.ndarray, width: int) -> list[tuple[str, float | None]]:
    """Flag footpoints far from support or sensitive to the held-out refits."""
    if not quality["valid"]:
        return [("invalid_calibration", None)] * len(feet)
    if len(feet) == 0:
        return []
    projected = np.array([
        cv2.perspectiveTransform(feet.astype(np.float32)[None], matrix)[0] for matrix in refits
    ])
    sensitivity = np.percentile(np.linalg.norm(projected - raw, axis=2) / 100, 90, axis=0)
    hull = cv2.convexHull(fit.image_inliers)
    result = []
    for index, (x, y) in enumerate(feet):
        if not np.isfinite(raw[index]).all():
            result.append(("outside_pitch", None))
            continue
        spread = float(sensitivity[index])
        support = cv2.pointPolygonTest(hull, (float(x), float(y)), measureDist=True)
        if support < -0.16 * width:
            status = "outside_landmark_support"
        elif not np.isfinite(spread) or spread > 2.5:
            status = "projection_sensitive"
        else:
            status = "usable"
        result.append((status, spread if np.isfinite(spread) else None))
    return result


def pitch_meters(position: np.ndarray) -> np.ndarray:
    """Convert the upstream centimeter template to pitch-template meters."""
    return np.asarray(position, dtype=float) / 100


def project_feet(view: ViewTransformer | None, people: sv.Detections) -> np.ndarray:
    anchors = people.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    projected = np.full((len(people), 2), np.nan, dtype=np.float32)
    if view is None or len(people) == 0:
        return projected
    points = view.transform_points(anchors)
    # Ignore points outside the reference pitch rather than snapping them to its edges.
    inside = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1)
    inside &= (points <= [PITCH.length, PITCH.width]).all(axis=1)
    projected[inside] = points[inside]
    return projected
