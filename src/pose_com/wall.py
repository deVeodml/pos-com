from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import json
import numpy as np
import cv2

Point = Tuple[float, float]

@dataclass
class WallCalibration:
    """영상 픽셀 좌표 -> 벽 좌표(예: cm)로 변환하기 위한 호모그래피 기반 보정."""
    H: np.ndarray              # 3x3 homography (image->wall)
    wall_size: Tuple[float,float]  # (W, H) in wall units (e.g., cm)

    @staticmethod
    def load_from_json(path: Path) -> "WallCalibration":
        """
        JSON 포맷:
        {
          "image_points": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],  // TL, TR, BR, BL (image px)
          "wall_points":  [[0,0],[W,0],[W,H],[0,H]],          // 벽 좌표계 기준점
          "wall_size": [W, H]
        }
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        img_pts = np.array(data["image_points"], dtype=np.float32)         # (4,2)
        wall_pts = np.array(data.get("wall_points", []), dtype=np.float32) # (4,2) optional
        if wall_pts.size == 0:
            W, H = data["wall_size"]
            wall_pts = np.array([[0,0],[W,0],[W,H],[0,H]], dtype=np.float32)
        H, _ = cv2.findHomography(img_pts, wall_pts, method=0)
        return WallCalibration(H=H, wall_size=(float(wall_pts[2,0]), float(wall_pts[2,1])))

    def img_to_wall(self, pts_img: np.ndarray) -> np.ndarray:
        """
        pts_img: (N,2) float32 in image pixels
        return  : (N,2) float32 in wall units (same unit as wall_size)
        """
        pts = cv2.perspectiveTransform(pts_img.reshape(-1,1,2), self.H).reshape(-1,2)
        return pts

    def draw_wall_grid(self, frame, step: float = 50.0, color=(0,255,255), thickness=1, alpha=0.25):
        """벽 좌표계 그리드를 영상 위에 대략적으로 표시 (시각 안내용)."""
        overlay = frame.copy()
        H_inv = np.linalg.inv(self.H)
        W, Hh = self.wall_size
        # 수직선들 (x = k*step)
        x = 0.0
        while x <= W:
            wall_line = np.array([[x,0],[x,Hh]], dtype=np.float32).reshape(-1,1,2)
            img_line = cv2.perspectiveTransform(wall_line, H_inv).reshape(-1,2)
            cv2.line(overlay, tuple(img_line[0].astype(int)), tuple(img_line[1].astype(int)), color, thickness)
            x += step
        # 수평선들 (y = k*step)
        y = 0.0
        while y <= Hh:
            wall_line = np.array([[0,y],[W,y]], dtype=np.float32).reshape(-1,1,2)
            img_line = cv2.perspectiveTransform(wall_line, H_inv).reshape(-1,2)
            cv2.line(overlay, tuple(img_line[0].astype(int)), tuple(img_line[1].astype(int)), color, thickness)
            y += step
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
