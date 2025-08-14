# Mediapipe 구동 + 프레임 단위 Com 파이프라인
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple, Optional, List

import cv2
import mediapipe as mp
import numpy as np

from .segments import build_segments_px
from .geometry import weighted_center
from .visualize import draw_pose, draw_center_of_mass, draw_com_trail
from .wall import WallCalibration
from .heatmap import Heatmap2D
from .holds import Holds

POSE = mp.solutions.pose

@dataclass
class AnalyzerConfig:
    vis_thresh: float = 0.6
    trail_len: int = 60
    model_complexity: int = 1
    # 새 옵션
    wall_calib: Optional[WallCalibration] = None
    holds: Optional[Holds] = None
    heatmap: Optional[Heatmap2D] = None
    draw_grid: bool = False
    overlay_heatmap: bool = True

class CoMAnalyzer:
    def __init__(self, width: int, height: int, fps: float, cfg: AnalyzerConfig):
        self.width = width
        self.height = height
        self.fps = fps
        self.cfg = cfg
        self.pose = POSE.Pose(
            static_image_mode=False,
            model_complexity=cfg.model_complexity,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=max(1, cfg.trail_len))
        self.frame_idx = 0
        # 히트맵 누적용
        self._wall_xs: List[float] = []
        self._wall_ys: List[float] = []

    def _append_heat(self, cx_px: float, cy_px: float):
        if self.cfg.wall_calib is None or self.cfg.heatmap is None:
            return
        pts_img = np.array([[cx_px, cy_px]], dtype=np.float32)
        pts_wall = self.cfg.wall_calib.img_to_wall(pts_img)
        xw, yw = float(pts_wall[0,0]), float(pts_wall[0,1])
        self._wall_xs.append(xw)
        self._wall_ys.append(yw)

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.pose.process(rgb)
        rgb.flags.writeable = True

        com_xy: Tuple[Optional[float], Optional[float]] = (None, None)

        if result.pose_landmarks:
            draw_pose(frame, result.pose_landmarks)
            lms = result.pose_landmarks.landmark
            seg_points, seg_weights = build_segments_px(
                lms, self.width, self.height, self.cfg.vis_thresh
            )
            if seg_points:
                c = weighted_center(seg_points, seg_weights)
                if c is not None:
                    cx, cy = c
                    com_xy = (cx, cy)
                    draw_center_of_mass(frame, cx, cy)
                    # 히트맵 좌표 누적 (벽 좌표로 변환)
                    self._append_heat(cx, cy)

        # 오버레이(벽 그리드, 홀드, 히트맵)
        if self.cfg.wall_calib and self.cfg.draw_grid:
            self.cfg.wall_calib.draw_wall_grid(frame, step=50.0, alpha=0.25)
        if self.cfg.holds and self.cfg.wall_calib:
            self.cfg.holds.draw_on_frame(frame, self.cfg.wall_calib)
        if self.cfg.overlay_heatmap and self.cfg.heatmap and self.cfg.wall_calib:
            # frame 단위로 현재까지 누적된 heat를 덮어쓰기
            tmp_heat = Heatmap2D(self.cfg.heatmap.wall_size, self.cfg.heatmap.bins, self.cfg.heatmap.sigma)
            tmp_heat.add_points(self._wall_xs, self._wall_ys)
            tmp_heat.overlay_on_frame(frame, self.cfg.wall_calib, alpha=0.28)

        # trail (픽셀 기준 CoM)
        if com_xy[0] is not None and com_xy[1] is not None:
            self.trail.append((com_xy[0], com_xy[1]))
        draw_com_trail(frame, self.trail)

        t_sec = self.frame_idx / self.fps
        self.frame_idx += 1
        return frame, t_sec, com_xy

    def close(self):
        self.pose.close()

    def finalize_heatmap(self):
        """세션 종료시 한 번 호출해서 실제 히트맵 객체에 누적 저장."""
        if self.cfg.heatmap:
            self.cfg.heatmap.add_points(self._wall_xs, self._wall_ys)
