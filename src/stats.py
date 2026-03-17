"""
Compute statistics from detected punch timestamps.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def analyze_punches(peaks, fps):

    times = peaks / fps

    duration = times[-1] - times[0]

    punches = len(times)

    punches_per_min = punches / (duration / 60)

    intervals = np.diff(times)

    return times, intervals, punches_per_min


def plot_intervals(intervals, out_path="outputs/inter_punch_intervals.png"):

    Path("outputs").mkdir(exist_ok=True)

    plt.figure(figsize=(6,4))

    plt.hist(intervals, bins=20)

    plt.xlabel("Inter-Punch Interval (s)")
    plt.ylabel("Count")

    plt.title("Distribution of Punch Timing")

    plt.tight_layout()

    plt.savefig(out_path)

    plt.close()

    print(f"Interval histogram saved to {out_path}")