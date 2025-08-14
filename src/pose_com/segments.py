# 분절 정의 + 질량 가중치 + 분절 중심 계산
from __future__ import annotations
from typing import List, Sequence, Tuple
import mediapipe as mp
from .geometry import mid, avg

Point = Tuple[float, float]

SEGMENT_WEIGHTS = {
    "head": 0.08,
    "torso": 0.43,
    "upper_arm": 0.027,
    "forearm": 0.016,
    "hand": 0.006,
    "thigh": 0.142,
    "shank": 0.043,
    "foot": 0.015,
}

POSE = mp.solutions.pose
LANDMARK = POSE.PoseLandmark

def _mp2px(lm, w: int, h: int):
    return (int(lm.x * w), int(lm.y * h), float(lm.visibility or 0.0))

def build_segments_px(lms, w: int, h: int, vis_thresh: float = 0.6) -> Tuple[List[Point], List[float]]:
    coords = {}
    for lm_name in LANDMARK:
        idx = lm_name.value
        x, y, v = _mp2px(lms[idx], w, h)
        coords[idx] = ((x, y), v)

    def get(idx: int):
        return coords[idx]

    def seg_point(pairs: Sequence[Tuple[int, int]], fallback: Sequence[int] | int | None = None):
        pts = []
        for i, j in pairs:
            (pi, vi) = get(i)
            (pj, vj) = get(j)
            if vi >= vis_thresh and vj >= vis_thresh:
                pts.append(mid(pi, pj))
        if pts:
            return avg(pts), True
        if fallback is not None:
            candidates = [fallback] if isinstance(fallback, int) else list(fallback)
            for idx in candidates:
                (p, v) = get(idx)
                if v >= vis_thresh:
                    return (float(p[0]), float(p[1])), True
        return (None, None), False

    NOSE = LANDMARK.NOSE.value
    L_SH, R_SH = LANDMARK.LEFT_SHOULDER.value, LANDMARK.RIGHT_SHOULDER.value
    L_EL, R_EL = LANDMARK.LEFT_ELBOW.value, LANDMARK.RIGHT_ELBOW.value
    L_WR, R_WR = LANDMARK.LEFT_WRIST.value, LANDMARK.RIGHT_WRIST.value
    L_HI, R_HI = LANDMARK.LEFT_HIP.value, LANDMARK.RIGHT_HIP.value
    L_KN, R_KN = LANDMARK.LEFT_KNEE.value, LANDMARK.RIGHT_KNEE.value
    L_AN, R_AN = LANDMARK.LEFT_ANKLE.value, LANDMARK.RIGHT_ANKLE.value
    L_EA, R_EA = LANDMARK.LEFT_EAR.value, LANDMARK.RIGHT_EAR.value

    seg_points: List[Point] = []
    seg_weights: List[float] = []

    (head_pt, ok) = seg_point([], fallback=[NOSE, L_EA, R_EA])
    if ok:
        seg_points.append(head_pt)
        seg_weights.append(SEGMENT_WEIGHTS["head"])

    torso_candidates = []
    (shoulder_mid, ok_sh) = seg_point([(L_SH, R_SH)])
    if ok_sh:
        torso_candidates.append(shoulder_mid)
    (hip_mid, ok_hp) = seg_point([(L_HI, R_HI)])
    if ok_hp:
        torso_candidates.append(hip_mid)
    if torso_candidates:
        torso_pt = avg(torso_candidates) if len(torso_candidates) > 1 else torso_candidates[0]
        seg_points.append(torso_pt)
        seg_weights.append(SEGMENT_WEIGHTS["torso"])

    for s, e in [(L_SH, L_EL), (R_SH, R_EL)]:
        (pt, ok) = seg_point([(s, e)])
        if ok:
            seg_points.append(pt)
            seg_weights.append(SEGMENT_WEIGHTS["upper_arm"])
    for e, wpt in [(L_EL, L_WR), (R_EL, R_WR)]:
        (pt, ok) = seg_point([(e, wpt)])
        if ok:
            seg_points.append(pt)
            seg_weights.append(SEGMENT_WEIGHTS["forearm"])
    for wpt in [L_WR, R_WR]:
        (p, v) = get(wpt)
        if v >= vis_thresh:
            seg_points.append((float(p[0]), float(p[1])))
            seg_weights.append(SEGMENT_WEIGHTS["hand"])

    for hpt, kpt in [(L_HI, L_KN), (R_HI, R_KN)]:
        (pt, ok) = seg_point([(hpt, kpt)])
        if ok:
            seg_points.append(pt)
            seg_weights.append(SEGMENT_WEIGHTS["thigh"])
    for kpt, apt in [(L_KN, L_AN), (R_KN, R_AN)]:
        (pt, ok) = seg_point([(kpt, apt)])
        if ok:
            seg_points.append(pt)
            seg_weights.append(SEGMENT_WEIGHTS["shank"])
    for apt in [L_AN, R_AN]:
        (p, v) = get(apt)
        if v >= vis_thresh:
            seg_points.append((float(p[0]), float(p[1])))
            seg_weights.append(SEGMENT_WEIGHTS["foot"])

    return seg_points, seg_weights
