"""
Full pipeline for punch detection using classical motion-based signal processing.

Pipeline:
    video → preprocessing → motion signal → smoothing → peak detection
         → punch timestamps → statistics → combo detection
"""

from pathlib import Path
import cv2

from src.config import VideoConfig
from src.io_video import open_video, read_meta, get_frame_at
from src.preprocess import preprocess_frame
from src.viz import save_frames_bgr, draw_text, ensure_dir

from src.motion import compute_motion_signal
from src.viz_motion import plot_motion_signal, plot_peaks
from src.detect import detect_punches

from src.evaluate import save_punch_times
from src.stats import analyze_punches, plot_intervals
from src.combos import detect_combos, combo_statistics


def main():

    cfg = VideoConfig()
    video_path = Path(cfg.video_path)

    # ------------------------------------------------
    # Phase 1 — Video metadata
    # ------------------------------------------------

    cap = open_video(video_path)
    meta = read_meta(cap, video_path)

    duration_s = meta.frame_count / meta.fps if meta.fps > 0 else float("nan")

    print("=== VIDEO METADATA ===")
    print(f"Path       : {meta.path}")
    print(f"Codec      : {meta.codec}")
    print(f"FPS        : {meta.fps:.3f}")
    print(f"Frames     : {meta.frame_count}")
    print(f"Resolution : {meta.width} x {meta.height}")
    print(f"Duration   : {duration_s:.2f} s")

    # ------------------------------------------------
    # Phase 2 — Save raw and preprocessed preview frames
    # ------------------------------------------------

    sample_indices = []

    if meta.frame_count > 0:

        candidates = [
            0,
            int(0.25 * (meta.frame_count - 1)),
            int(0.50 * (meta.frame_count - 1)),
            int(0.75 * (meta.frame_count - 1)),
            meta.frame_count - 1,
        ]

        seen = set()

        for c in candidates:
            if c not in seen and c >= 0:
                sample_indices.append(c)
                seen.add(c)

    raw_frames = []
    pre_frames = []

    for idx in sample_indices[: cfg.inspect_n_frames]:

        frame_bgr = get_frame_at(cap, idx)

        if frame_bgr is None:
            continue

        raw_annot = draw_text(frame_bgr, f"RAW frame={idx}  t={idx/meta.fps:.2f}s")
        raw_frames.append((idx, raw_annot))

        pre = preprocess_frame(
            frame_bgr,
            to_grayscale=cfg.to_grayscale,
            resize_width=cfg.resize_width,
            roi_xywh=cfg.roi_xywh if cfg.use_roi else None,
        )

        if pre.ndim == 2:
            pre_bgr = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)
        else:
            pre_bgr = pre

        pre_annot = draw_text(pre_bgr, f"PRE frame={idx}")
        pre_frames.append((idx, pre_annot))

    save_frames_bgr(raw_frames, cfg.inspection_out_dir)
    print(f"\nSaved {len(raw_frames)} RAW inspection frames to: {cfg.inspection_out_dir}")

    pre_dir = Path("outputs/preprocess_preview")
    ensure_dir(pre_dir)

    save_frames_bgr(pre_frames, pre_dir)
    print(f"Saved {len(pre_frames)} PREPROCESSED frames to: {pre_dir}")

    cap.release()

    # ------------------------------------------------
    # Phase 3 — Motion signal
    # ------------------------------------------------

    print("\nComputing motion signal...")

    motion, fps = compute_motion_signal(cfg)

    plot_motion_signal(motion, fps)

    # ------------------------------------------------
    # Phase 4 — Punch detection
    # ------------------------------------------------

    print("Detecting punches...")

    peaks, norm_signal = detect_punches(motion, fps)

    print("Detected punches:", len(peaks))

    plot_peaks(norm_signal, peaks, fps)

    # ------------------------------------------------
    # Phase 5 — Save timestamps + statistics
    # ------------------------------------------------

    save_punch_times(peaks, fps)

    times, intervals, ppm = analyze_punches(peaks, fps)

    print(f"Punch rate: {ppm:.2f} punches/min")

    plot_intervals(intervals)

    # ------------------------------------------------
    # Phase 6 — Combo detection
    # ------------------------------------------------

    combos = detect_combos(times, gap=0.8)

    singles, c2, c3, c4, total = combo_statistics(combos)

    print("\nCombo statistics:")
    print("Single punches:", singles)
    print("2-punch combos:", c2)
    print("3-punch combos:", c3)
    print("4+ punch combos:", c4)
    print("Total combos:", total)


if __name__ == "__main__":
    main()