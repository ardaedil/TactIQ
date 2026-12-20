"""Optional in-process adapter for the separately installed PnLCalib release."""

from pathlib import Path
import sys

import cv2
import numpy as np

from .broadcast_calibration import CameraFit, CameraPose


class PnLCalib:
    def __init__(self, source, weights, device):
        import torch
        import yaml

        source, weights = Path(source).resolve(), Path(weights).resolve()
        sys.path.insert(0, str(source))
        try:
            from model.cls_hrnet import get_cls_net
            from model.cls_hrnet_l import get_cls_net as make_line_model
            from utils.utils_calib import FramebyFrameCalib
            from utils.utils_heatmap import (complete_keypoints, coords_to_dict,
                                             get_keypoints_from_heatmap_batch_maxpool,
                                             get_keypoints_from_heatmap_batch_maxpool_l)
        finally:
            sys.path.remove(str(source))
        self.torch, self.device = torch, device
        self.calibrator = FramebyFrameCalib(960, 540)
        self.convert, self.complete = coords_to_dict, complete_keypoints
        self.decode_points = get_keypoints_from_heatmap_batch_maxpool
        self.decode_lines = get_keypoints_from_heatmap_batch_maxpool_l
        self.models = []
        for build, config, name in ((get_cls_net, "hrnetv2_w48.yaml", "MV_kp"),
                                    (make_line_model, "hrnetv2_w48_l.yaml", "MV_lines")):
            model = build(yaml.safe_load((source / "config" / config).read_text(encoding="utf-8")))
            model.load_state_dict(torch.load(weights / name, map_location="cpu", weights_only=True))
            self.models.append(model.to(device).eval())

    def __call__(self, frame):
        width, height = frame.shape[1], frame.shape[0]
        rgb = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device).float() / 255
        with self.torch.inference_mode():
            heatmaps, lines = (model(tensor)[:, :-1] for model in self.models)
            points = self.convert(self.decode_points(heatmaps), threshold=0.0712)[0]
            lines = self.convert(self.decode_lines(lines), threshold=0.2571)[0]
        points, lines = self.complete(points, lines, w=960, h=540)
        self.calibrator.update(points, lines)
        try:
            result = self.calibrator.heuristic_voting(refine=False, refine_lines=True)
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            result = None
        if not result or not np.isfinite(result["rep_err"]) or result["rep_err"] > 38:
            return CameraFit(reason="pnlcalib_no_reliable_pose")
        params = result["cam_params"]
        center = np.asarray(params["position_meters"])
        rotation = np.asarray(params["rotation_matrix"])
        fx, fy = params["x_focal_length"], params["y_focal_length"]
        cx, cy = params["principal_point"]
        intrinsics = np.array([[fx * width / 960, 0, cx * width / 960],
                               [0, fy * height / 540, cy * height / 540], [0, 0, 1]])
        # PnLCalib puts the origin at the pitch center.
        matrix = intrinsics @ np.column_stack((rotation[:, :2], rotation @ (np.array([-52.5, -34, 0]) - center)))
        if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8:
            return CameraFit(reason="pnlcalib_unstable_projection")
        error = float(result["rep_err"])
        quality = float((1 - min(error / 38, 1)) * min(len(points) / 8, 1))
        pose = CameraPose(float(fx * width / 960), rotation, center + [52.5, 34, 0])
        return CameraFit(matrix, quality, "pnlcalib", inliers=len(points), pose=pose)
