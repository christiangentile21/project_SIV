"""
Visualization helpers.
For Phase 1: save a few sample frames to confirm video decoding is correct.

Signal-processing view: these are "debug probes" on x[t] before we compute motion energy.
"""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_frames_bgr(frames: List[Tuple[int, np.ndarray]], out_dir: Path) -> None:
    """
    Save frames as PNG with frame indices in filenames.
    """
    ensure_dir(out_dir)
    for idx, frame_bgr in frames:
        out_path = out_dir / f"frame_{idx:06d}.png"
        # cv2.imwrite expects BGR
        cv2.imwrite(str(out_path), frame_bgr)


def draw_text(frame_bgr: np.ndarray, text: str, org=(10, 30)) -> np.ndarray:
    out = frame_bgr.copy()
    cv2.putText(
        out,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return out