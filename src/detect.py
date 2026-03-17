"""
Detect punch events from the motion energy signal.

Signal processing pipeline:
    motion signal
        ↓
    smoothing (Savitzky-Golay filter)
        ↓
    normalization
        ↓
    peak detection
"""

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def detect_punches(signal, fps):

    # --- smoothing ---
    smoothed = savgol_filter(signal, window_length=31, polyorder=3)

    # --- normalize ---
    norm = (smoothed - np.min(smoothed)) / (np.max(smoothed) - np.min(smoothed))

    # --- peak detection parameters ---
    min_distance = int(0.20 * fps)  # ~200 ms

    peaks, properties = find_peaks(
        norm,
        distance=min_distance,
        prominence=0.15
    )

    return peaks, norm