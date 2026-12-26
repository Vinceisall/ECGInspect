"""Reference-free evidence for checking the primary beat series."""
import numpy as np
from prepare import N, STEP, count, unmatched

EXTRA = ["x_only", "g_only", "merge_max", "merge_sum", "split_max", "split_sum"]


def neighborhood(rr, width, radius=10):
    """Median of up to radius intervals on each side of a width-interval edit."""
    size = len(rr) - width + 1
    if size <= 0:
        return np.empty(0)
    padded = np.pad(np.asarray(rr, float), radius, constant_values=np.nan)
    blocks = np.lib.stride_tricks.sliding_window_view(padded, radius*2 + width)
    context = np.column_stack((blocks[:, :radius], blocks[:, -radius:]))
    if len(rr) == width:
        return np.full(size, np.nan)
    return np.nanmedian(context, axis=1)


def evidence(primary):
    """Return positions and positive gains for hypothetical edits, in samples."""
    p = np.asarray(primary, dtype=np.int64)
    rr = np.diff(p).astype(float)
    if np.any(rr <= 0):
        raise ValueError("Expected unique beats in increasing order")
    local = neighborhood(rr, 2)
    a, b = rr[:-1], rr[1:]
    merge = ((abs(np.log(a/local)) + abs(np.log(b/local))) / 2
             - abs(np.log((a+b)/local)))
    local = neighborhood(rr, 1)
    split = abs(np.log(rr/local)) - abs(np.log(rr/(2*local)))
    def gain(v):
        return np.round(np.maximum(0, np.nan_to_num(v)), 10)
    return (p[1:-1], gain(merge)), ((p[:-1]+p[1:])//2, gain(split))


def aggregate(positions, gains):
    bins = positions // STEP
    valid = (bins >= 0) & (bins < N)
    mx, total = np.zeros(N), np.zeros(N)
    np.maximum.at(mx, bins[valid], gains[valid])
    np.add.at(total, bins[valid], gains[valid])
    return mx, total


def local_features(primary, secondary):
    a,b = unmatched(primary, secondary)
    merge, split = evidence(primary)
    return np.column_stack([count(a),count(b),*aggregate(*merge),*aggregate(*split)])


def simple_rules(x):
    local = np.maximum(x[:,13],x[:,15])
    # Use a dense lexicographic rank. Equal pairs remain equal for fair tie handling.
    pairs = np.column_stack((x[:,1], local))
    _, rank = np.unique(pairs, axis=0, return_inverse=True)
    return dict(local_rule=local, ratio_local=rank.ravel())
