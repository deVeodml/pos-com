# argparse 엔트리 포인트(메인 스크립트)
from __future__ import annotations
import argparse
from pathlib import Path

from .io_utils import VideoIO, CsvLogger
from .analyzer import AnalyzerConfig, CoMAnalyzer
from .wall import WallCalibration
from .holds import Holds
from .heatmap import Heatmap2D

def parse_args():
    ap = argparse.ArgumentParser(description="Climbing-focused CoM analyzer with wall calibration, holds, and heatmap.")
    ap.add_argument("--input", required=True, help="Input video path (.mp4/.mov)")
    ap.add_argument("--output", default=None, help="Output annotated mp4 (default: <input>_com.mp4)")
    ap.add_argument("--csv", default=None, help="CSV path to save per-frame CoM (frame_idx,time_sec,x,y)")
    ap.add_argument("--vis-thresh", type=float, default=0.6, help="Visibility threshold (default: 0.6)")
    ap.add_argument("--trail", type=int, default=60, help="Frames of CoM trail (default: 60)")
    ap.add_argument("--model-complexity", type=int, default=1, choices=[0,1,2], help="MediaPipe model complexity")

    # NEW: calibration/holds/heatmap
    ap.add_argument("--calib", default=None, help="Wall calibration JSON path")
    ap.add_argument("--holds", default=None, help="Holds JSON path")
    ap.add_argument("--heatmap-out", default=None, help="Output PNG for wall-space CoM heatmap")
    ap.add_argument("--heatmap-bins", type=str, default="60,90", help="Heatmap bins as 'nx,ny' (default: 60,90)")
    ap.add_argument("--heatmap-sigma", type=float, default=2.0, help="Gaussian blur sigma for heatmap (default: 2.0)")
    ap.add_argument("--draw-grid", action="store_true", help="Draw wall grid overlay")
    ap.add_argument("--no-heatmap-overlay", action="store_true", help="Disable live heatmap overlay on video")

    return ap.parse_args()

def main():
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Input video not found: {in_path}")
    out_path = Path(args.output) if args.output else in_path.with_name(in_path.stem + "_com.mp4")
    csv_path = Path(args.csv) if args.csv else None

    # 벽 보정 로드
    wall_calib = None
    if args.calib:
        wall_calib = WallCalibration.load_from_json(Path(args.calib))

    # 홀드 로드
    holds = None
    if args.holds:
        holds = Holds.load_from_json(Path(args.holds))

    # 히트맵 준비
    heatmap = None
    if args.heatmap_out:
        if wall_calib is None:
            raise SystemExit("--heatmap-out 을 사용하려면 --calib 로 벽 보정이 필요합니다.")
        nx, ny = [int(x.strip()) for x in args.heatmap_bins.split(",")]
        heatmap = Heatmap2D(wall_size=wall_calib.wall_size, bins=(nx,ny), sigma=args.heatmap_sigma)

    v = VideoIO(in_path, out_path)
    cap, writer, fps, width, height = v.open()

    cfg = AnalyzerConfig(
        vis_thresh=args.vis_thresh,
        trail_len=args.trail,
        model_complexity=args.model_complexity,
        wall_calib=wall_calib,
        holds=holds,
        heatmap=heatmap,
        draw_grid=args.draw_grid,
        overlay_heatmap=not args.no_heatmap_overlay,
    )
    analyzer = CoMAnalyzer(width, height, fps, cfg)
    csv_logger = CsvLogger(csv_path)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame, t_sec, (cx, cy) = analyzer.process_frame(frame)
            csv_logger.write(analyzer.frame_idx - 1, t_sec, cx, cy)
            writer.write(frame)
    finally:
        analyzer.finalize_heatmap()
        analyzer.close()
        cap.release()
        writer.release()
        csv_logger.close()

    print(f"[OK] Saved video: {out_path}")
    if csv_path:
        print(f"[OK] Saved CSV : {csv_path}")
    if heatmap and args.heatmap_out:
        heatmap.save_png(Path(args.heatmap_out))
        print(f"[OK] Saved Heatmap PNG: {args.heatmap_out}")

if __name__ == "__main__":
    main()
