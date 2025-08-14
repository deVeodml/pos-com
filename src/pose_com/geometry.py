# 기하 유틸 ( 평균 / 가중평균 / 선그리기 등)
from __future__ import annotations
from typing import Iterable, List, Sequence, Tuple
import numpy as np
import cv2

Point = Tuple[float, float]

def mid(p1: Point, p2: Point) -> Point:
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)

def avg(points: Sequence[Point]) -> Point:
    pts = np.asarray(points, dtype=float)
    return float(pts[:,0].mean()), float(pts[:,1].mean())

def weighted_center(points: Sequence[Point], weights: Sequence[float]) -> Point | None:
    pts = np.asarray(points, dtype=float)
    ws  = np.asarray(weights, dtype=float)
    s = ws.sum()
    if s <= 1e-8 or len(pts) == 0:
        return None
    c = (pts * ws[:, None]).sum(axis=0) / s
    return float(c[0]), float(c[1])

def draw_trail(img, trail: Iterable[Point], radius: int = 3) -> None:
    trail_list: List[Point] = list(trail)
    n = len(trail_list)
    for i, (x, y) in enumerate(trail_list):
        if x is None or y is None:
            continue
        alpha = (i + 1) / n
        color = (0, int(255 * alpha), 255)
        cv2.circle(img, (int(x), int(y)), radius, color, -1)
