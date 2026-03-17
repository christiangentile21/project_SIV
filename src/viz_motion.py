"""
Plot the motion signal.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_motion_signal(signal: np.ndarray, fps: float, out_path="outputs/motion_signal.png"):

    Path("outputs").mkdir(exist_ok=True)

    t = np.arange(len(signal)) / fps

    plt.figure(figsize=(12, 4))
    plt.plot(t, signal)
    plt.xlabel("Time (s)")
    plt.ylabel("Motion Energy")
    plt.title("Motion Energy Signal")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    print(f"Motion plot saved to {out_path}")

def plot_peaks(signal, peaks, fps, out_path="outputs/detected_punches.png"):

    import matplotlib.pyplot as plt
    import numpy as np

    t = np.arange(len(signal)) / fps

    plt.figure(figsize=(12,4))
    plt.plot(t, signal, label="motion signal")

    plt.scatter(
        peaks / fps,
        signal[peaks],
        color="red",
        label="detected punches"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Motion Energy")
    plt.title("Detected Punch Events")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    print(f"Detection plot saved to {out_path}")