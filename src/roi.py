"""
Interactive ROI selection using OpenCV GUI.

(a) What it does:
    - Shows a frame and lets you drag a rectangle (ROI).
    - Returns (x, y, w, h)

(b) Why needed:
    - ROI is the biggest robustness lever for classical motion detection.

(c) How to tune:
    - Include punching arm + target area
    - Exclude moving background, feet, spectators, timer overlays

(d) Failure modes:
    - If you include the whole frame with camera shake -> noisy motion energy
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2


def select_roi_on_frame(video_path: Path, frame_idx: int = 0) -> Optional[Tuple[int, int, int, int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None

    # OpenCV returns (x, y, w, h)
    roi = cv2.selectROI("Select ROI (ENTER to confirm, ESC to cancel)", frame, showCrosshair=True)
    cv2.destroyAllWindows()

    x, y, w, h = roi
    if w == 0 or h == 0:
        return None
    return int(x), int(y), int(w), int(h)