"""
Compute motion energy signal from video frames.

Method: frame differencing

Signal processing idea:
    motion_score[t] = amount of pixel change between frame t and t-1
"""

import cv2
import numpy as np

from src.preprocess import preprocess_frame
from src.config import VideoConfig
from src.io_video import open_video, iter_frames


def compute_motion_signal(cfg: VideoConfig):
    """
    Returns
    -------
    motion_scores : np.ndarray
        motion score per frame
    fps : float
    """

    cap = open_video(cfg.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    prev = None
    motion_scores = []

    for idx, frame in iter_frames(cap):

        frame_p = preprocess_frame(
            frame,
            to_grayscale=cfg.to_grayscale,
            resize_width=cfg.resize_width,
            roi_xywh=cfg.roi_xywh if cfg.use_roi else None,
        )

        if prev is None:
            prev = frame_p
            motion_scores.append(0)
            continue

        # --- frame differencing ---
        diff = cv2.absdiff(frame_p, prev)

        # --- blur to remove noise ---
        diff = cv2.GaussianBlur(diff, (5, 5), 0)

        # --- threshold ---
        _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # --- morphological filtering ---
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # --- motion score ---
        score = np.sum(mask) / 255.0
        motion_scores.append(score)

        prev = frame_p

    cap.release()

    return np.array(motion_scores), fps