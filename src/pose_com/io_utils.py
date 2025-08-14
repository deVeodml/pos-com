# 비디오 입출력, CSV 로깅 유틸리티
# 이 모듈은 비디오 파일을 읽고 쓰는 기능과 CSV 파일에 데이터를 기록하는 기능을 제공합니다.
# VideoIO 클래스는 비디오 파일을 열고, 프레임을 읽고, 결과를 저장하는 기능을 포함합니다.
# CsvLogger 클래스는 CSV 파일에 프레임 인덱스, 시간, CoM 좌표를 기록합니다.

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import csv
import cv2
import shutil
import subprocess
import sys

@dataclass
class VideoIO:
    input_path: Path
    output_path: Path
    # 변환 옵션(필요시 끄고 켜세요)
    reencode_mov: bool = True  # MOV→MP4 시 재인코딩(H.264/AAC). True가 호환성 가장 좋음.
    fast_copy_mov: bool = False  # 코덱 호환될 때만 '-c copy' 시도(빠름, 실패 가능)

    def _has_ffmpeg(self) -> bool:
        return shutil.which("ffmpeg") is not None

    def _convert_mov_to_mp4(self, mov_path: Path) -> Path:
        """
        MOV를 MP4로 변환하여 mp4 경로를 반환.
        기본은 H.264/AAC로 재인코딩(호환성 우선).
        fast_copy_mov=True면 먼저 -c copy 시도 후 실패하면 재인코딩.
        """
        if not self._has_ffmpeg():
            raise SystemExit(
                "ffmpeg가 설치되어 있지 않습니다. 다음으로 설치하세요:\n  brew install ffmpeg"
            )

        mp4_path = mov_path.with_name(mov_path.stem + "_converted.mp4")

        # 이미 변환되어 있으면 재사용
        if mp4_path.exists() and mp4_path.stat().st_size > 0:
            return mp4_path

        def run_ffmpeg(args: list[str]) -> Tuple[bool, str]:
            try:
                proc = subprocess.run(
                    ["ffmpeg", *args],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                ok = proc.returncode == 0
                return ok, proc.stdout
            except Exception as e:
                return False, str(e)

        # 1) 빠른 복사 시도(옵션)
        if self.fast_copy_mov:
            ok, log = run_ffmpeg([
                "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(mov_path),
                "-c", "copy",
                str(mp4_path),
            ])
            if ok and mp4_path.exists() and mp4_path.stat().st_size > 0:
                return mp4_path
            # 실패 시 로그 참고용 출력(치명적 에러 아님)
            print("[ffmpeg copy 실패 → 재인코딩 시도]\n", log, file=sys.stderr)

        # 2) 재인코딩(가장 호환성 좋음)
        if self.reencode_mov:
            ok, log = run_ffmpeg([
                "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(mov_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",  # 품질/용량 균형
                "-c:a", "aac", "-b:a", "192k",
                str(mp4_path),
            ])
            if not ok or not mp4_path.exists() or mp4_path.stat().st_size == 0:
                raise SystemExit(f"ffmpeg 재인코딩 실패: {mov_path}\n{log}")
            return mp4_path

        # 어떤 모드도 활성화되지 않은 경우(이론상 오지 않음)
        raise SystemExit("MOV 변환 설정이 비활성화되어 변환할 수 없습니다.")

    def _prepare_input(self) -> Path:
        """
        입력 파일 확장자를 확인하여:
        - .mov → .mp4로 변환 후 mp4 경로 반환
        - .mp4 → 그대로 반환
        - 그 외 → 그대로 시도(열기 실패 시 OpenCV가 에러)
        """
        suffix = self.input_path.suffix.lower()
        if suffix == ".mov":
            return self._convert_mov_to_mp4(self.input_path)
        return self.input_path

    def open(self):
        """
        비디오 캡처 열기 + 라이터 준비.
        (input이 mov면 내부적으로 mp4로 변환 후 그 파일을 엽니다)
        """
        real_input = self._prepare_input()

        cap = cv2.VideoCapture(str(real_input))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {real_input}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
        return cap, writer, fps, width, height


class CsvLogger:
    def __init__(self, csv_path: Optional[Path]):
        self._file = None
        self._writer = None
        if csv_path:
            self._file = open(csv_path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(["frame_idx", "time_sec", "com_x", "com_y"])

    def write(self, frame_idx: int, t_sec: float, x: float | None, y: float | None):
        if self._writer:
            self._writer.writerow([
                frame_idx, f"{t_sec:.6f}",
                "" if x is None else f"{x:.3f}",
                "" if y is None else f"{y:.3f}"
            ])

    def close(self):
        if self._file:
            self._file.close()
