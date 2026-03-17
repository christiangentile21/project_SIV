"""
Video I/O utilities: open video, read metadata, and sample frames.
Conceptually: the video is a discrete-time signal x[t] where each sample is an image.
We need fps (sampling rate) and frame count (signal length) for time conversion.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    codec: str


def open_video(video_path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    return cap


def read_meta(cap: cv2.VideoCapture, video_path: Path) -> VideoMeta:
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

    return VideoMeta(
        path=video_path,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        codec=codec,
    )


def iter_frames(
    cap: cv2.VideoCapture,
    max_frames: Optional[int] = None,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Yields (frame_idx, frame_bgr).
    """
    i = 0
    while True:
        if max_frames is not None and i >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1


def get_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    """
    Random access. Returns BGR frame or None.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        return None
    return frame