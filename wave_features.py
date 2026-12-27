"""ECG, detection and discrepancy channels. No annotation inputs."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly
from prepare import STEP, unmatched


def encode(signal, primary, secondary, windows):
    """Ten-second windows at 90 Hz. Scale estimated on the current recording only."""
    x = np.asarray(signal, float)
    if windows < 1 or len(x) < windows * STEP or not np.isfinite(x).all():
        raise ValueError("Invalid ECG input")
    # 0.6 s moving baseline removal followed by polyphase anti-alias filtering.
    x = resample_poly(x - uniform_filter1d(x, 216), 1, 4)[:windows * 900]
    scale = max(float(np.median(x.reshape(-1, 90).std(axis=1))), 1e-5)
    channels = np.zeros((5, len(x)), dtype=np.float32)
    channels[0] = np.clip(x / scale, -10, 10)
    only_p, only_q = unmatched(primary, secondary)
    for row, marks in enumerate((primary, secondary, only_p, only_q), 1):
        idx = np.asarray(marks, dtype=int) // 4
        idx = idx[(idx >= 0) & (idx < len(x))]
        channels[row, idx] = 1
    return channels.reshape(5, windows, 900).transpose(1, 0, 2).copy()
