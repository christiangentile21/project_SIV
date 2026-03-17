"""
All tunable parameters live here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class VideoConfig:
    video_path: Path = Path("data/video.mp4")

    # Inspection
    inspect_n_frames: int = 5
    save_inspection_frames: bool = True
    inspection_out_dir: Path = Path("outputs/inspect_frames")

    # Preprocessing
    to_grayscale: bool = True

    resize_width: Optional[int] = None

    # ROI
    use_roi = True
    roi_xywh = (200, 80, 500, 500)

    # Camera shake mitigation
    enable_global_motion_comp: bool = True