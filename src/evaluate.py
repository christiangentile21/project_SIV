"""
Utilities for saving and analyzing detected punches.
"""

import numpy as np
import csv
from pathlib import Path


def save_punch_times(peaks, fps, out_file="outputs/punch_times.csv"):

    Path("outputs").mkdir(exist_ok=True)

    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "time_s"])

        for p in peaks:
            writer.writerow([p, p / fps])

    print(f"Punch timestamps saved to {out_file}")