"""
Detect punch combinations based on time gaps.
"""

import numpy as np


def detect_combos(times, gap=0.4):
    """
    Detect combos using temporal clustering.

    gap : maximum time between punches to belong to same combo
    """

    combos = []
    current = [times[0]]

    for t in times[1:]:

        if t - current[-1] <= gap:
            current.append(t)
        else:
            combos.append(current)
            current = [t]

    combos.append(current)

    return combos


def combo_statistics(combos):

    lengths = [len(c) for c in combos]

    singles = sum(1 for l in lengths if l == 1)
    combos2 = sum(1 for l in lengths if l == 2)
    combos3 = sum(1 for l in lengths if l == 3)
    combos4 = sum(1 for l in lengths if l >= 4)

    total_combos = combos2 + combos3 + combos4

    return singles, combos2, combos3, combos4, total_combos