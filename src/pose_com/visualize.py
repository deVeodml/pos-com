# 스켈레톤/CoM/궤적 시각화 유틸
from __future__ import annotations
import cv2
import mediapipe as mp
from typing import Iterable, Tuple
from .geometry import draw_trail

POSE = mp.solutions.pose

def draw_pose(frame, pose_landmarks) -> None:
    mp.solutions.drawing_utils.draw_landmarks(
        frame, pose_landmarks, POSE.POSE_CONNECTIONS
    )

def draw_center_of_mass(frame, cx: float, cy: float) -> None:
    cv2.circle(frame, (int(cx), int(cy)), 8, (0, 0, 255), -1)
    cv2.putText(frame, "CoM", (int(cx) - 10, int(cy) - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.line(frame, (int(cx), int(cy)), (int(cx), frame.shape[0] - 1), (0, 0, 255), 1)

def draw_com_trail(frame, trail: Iterable[Tuple[float, float]]) -> None:
    draw_trail(frame, trail)
