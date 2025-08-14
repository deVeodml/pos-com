from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt

@dataclass
class Heatmap2D:
    wall_size: Tuple[float,float]      # (W,H) in wall units
    bins: Tuple[int,int] = (60, 90)    # (nx, ny)
    sigma: float = 0.0                  # 가우시안 블러 강도 (0이면 생략)

    def __post_init__(self):
        self.W, self.H = self.wall_size
        self.hist = np.zeros(self.bins, dtype=np.float32)  # (ny, nx)

    def add_points(self, xs, ys):
        """
        xs, ys: 벽 좌표계의 샘플들
        """
        xs = np.asarray(xs, dtype=np.float32)
        ys = np.asarray(ys, dtype=np.float32)
        # 유효 범위만
        mask = (xs >= 0) & (xs <= self.W) & (ys >= 0) & (ys <= self.H)
        xs, ys = xs[mask], ys[mask]
        if xs.size == 0:
            return
        H, xedges, yedges = np.histogram2d(xs, ys, bins=self.bins, range=[[0,self.W],[0,self.H]])
        self.hist += H.T  # (ny, nx) 로 전치

    def _apply_blur(self, img):
        if self.sigma <= 0:
            return img
        k = max(3, int(6*self.sigma)//2*2+1)
        return cv2.GaussianBlur(img, (k,k), self.sigma)

    def save_png(self, out_path: Path, cmap="jet"):
        # 0~1 normalize
        h = self.hist.copy()
        if h.max() > 0:
            h /= h.max()
        h = self._apply_blur(h)
        plt.figure()
        plt.imshow(h, origin="lower", extent=[0,self.W,0,self.H], aspect="equal", cmap=cmap)
        plt.colorbar(label="Normalized dwell")
        plt.xlabel("Wall X")
        plt.ylabel("Wall Y")
        plt.title("CoM Heatmap")
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()

    def overlay_on_frame(self, frame, wall_calib, alpha=0.35, cmap=cv2.COLORMAP_JET):
        """
        현재 누적 히트맵을 프레임 위에 반투명 오버레이.
        """
        if wall_calib is None or self.hist.max() <= 0:
            return
        h = self.hist.copy()
        h /= h.max()
        h = self._apply_blur(h)
        # 히트맵을 벽 좌표계의 이미지로 렌더링
        heat_img = (h*255).astype(np.uint8)
        heat_img = cv2.applyColorMap(heat_img, cmap)  # (ny,nx,3)
        # 벽 크기를 기준으로 heat_img의 좌표를 img로 투영 (사각형 전체 워핑)
        H_inv = np.linalg.inv(wall_calib.H)
        # heat_img 크기를 벽 크기와 비율 맞추기
        nx, ny = self.bins[0], self.bins[1]
        src = np.float32([[0,0],[nx,0],[nx,ny],[0,ny]]).reshape(-1,1,2)
        # 벽 4점 -> img 4점
        wall_corners = np.float32([[0,0],[wall_calib.wall_size[0],0],[wall_calib.wall_size[0],wall_calib.wall_size[1]],[0,wall_calib.wall_size[1]]]).reshape(-1,1,2)
        img_corners = cv2.perspectiveTransform(wall_corners, H_inv)
        dst = img_corners
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(heat_img, M, (frame.shape[1], frame.shape[0]))
        cv2.addWeighted(warped, alpha, frame, 1-alpha, 0, frame)
