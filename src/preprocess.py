"""
Frame preprocessing: grayscale, optional resize, optional ROI crop.
This is the "front-end" conditioning stage before motion estimation.

(a) What it does:
    - Converts BGR -> gray
    - Resizes
    - Crops ROI

(b) Why needed:
    - Stabilizes the motion signal by reducing irrelevant spatial regions and noise
    - Speeds up later processing

(c) How to tune:
    - ROI: include athlete upper body + target/bag; exclude background/floor
    - resize_width: smaller = faster but too small loses subtle motion

(d) Failure modes:
    - ROI too tight: may miss glove motion -> missed punches
    - ROI too big: includes background motion -> false peaks
"""

from typing import Optional, Tuple

import cv2
import numpy as np


def resize_keep_aspect(frame: np.ndarray, new_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == new_width:
        return frame
    scale = new_width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(frame, (new_width, new_h), interpolation=cv2.INTER_AREA)


def crop_roi(frame: np.ndarray, roi_xywh: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi_xywh
    H, W = frame.shape[:2]
    # Clip safely
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return frame[y:y + h, x:x + w]


def preprocess_frame(
    frame_bgr: np.ndarray,
    to_grayscale: bool = True,
    resize_width: Optional[int] = None,
    roi_xywh: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    frame = frame_bgr

    if resize_width is not None:
        frame = resize_keep_aspect(frame, resize_width)

    if roi_xywh is not None:
        frame = crop_roi(frame, roi_xywh)

    if to_grayscale:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return frame