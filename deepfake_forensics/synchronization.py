"""Audio-visual synchronization-consistency check.

A lightweight, interpretable correlation between the video-branch and
audio-branch frame/segment probability traces. Low correlation flags coordinated
manipulations where neither modality alone is decisive. Computed from real
traces; no value is hardcoded.
"""

import numpy as np


def sync_score(pv_trace, pa_trace):
    """Pearson correlation between the two probability traces, resampled to a
    common length. Returns a value in [-1, 1] (higher = more consistent)."""
    pv = np.asarray(pv_trace, float)
    pa = np.asarray(pa_trace, float)
    if pv.size < 2 or pa.size < 2:
        return 0.0
    n = min(pv.size, pa.size)
    xv = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, pv.size), pv)
    xa = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, pa.size), pa)
    if np.std(xv) < 1e-8 or np.std(xa) < 1e-8:
        return 0.0
    return float(np.corrcoef(xv, xa)[0, 1])


def is_consistent(pv_trace, pa_trace, threshold=0.5):
    return sync_score(pv_trace, pa_trace) >= threshold
