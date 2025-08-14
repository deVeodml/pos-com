from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
import json
import cv2
import numpy as np

Point = Tuple[float,float]

@dataclass
class Hold:
    x: float
    y: float
    label: Optional[str] = None

@dataclass
class Holds:
    holds: List[Hold]

    @staticmethod
    def load_from_json(path: Path) -> "Holds":
        """
        JSON 포맷 예:
        {
          "unit": "cm",
          "holds": [
            {"x": 120.0, "y": 80.0, "label": "start-L"},
            {"x": 170.0, "y": 60.0, "label": "start-R"},
            {"x": 200.0, "y": 140.0, "label": "finish"}
          ]
        }
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        holds = [Hold(float(h["x"]), float(h["y"]), h.get("label")) for h in data.get("holds",[])]
        return Holds(holds)

    def draw_on_frame(self, frame, wall_calib, color=(255,0,0), radius=5, thickness=2):
        """
        홀드(벽 좌표)를 영상 프레임 위에 투영해서 그려줌.
        """
        if wall_calib is None:
            return
        pts_wall = np.array([[h.x, h.y] for h in self.holds], dtype=np.float32).reshape(-1,1,2)
        # wall->img
        H_inv = np.linalg.inv(wall_calib.H)
        pts_img = cv2.perspectiveTransform(pts_wall, H_inv).reshape(-1,2)
        for (x,y), h in zip(pts_img, self.holds):
            p = (int(x), int(y))
            cv2.circle(frame, p, radius, color, thickness)
            if h.label:
                cv2.putText(frame, h.label, (p[0]+6, p[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
