"""Positive monotone maps for expected error counts per ten seconds."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, xlogy

PROFILE = Path(__file__).resolve().parent / "calibration" / "edb.json"


def positive(x):
    v = np.asarray(x, dtype=float)
    if not v.size or not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError("Expected strictly positive finite rates")
    return v


def pairs(x, y):
    x = positive(x)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or not np.all(np.isfinite(y) & (y >= 0)):
        raise ValueError("Invalid reference counts")
    return x, y


def fit_counts(x, y, power=True):
    """Profile out the intercept. The score for slope is monotone."""
    x, y = pairs(x, y)
    total = y.sum()
    if total <= 0:
        raise ValueError("No calibration events")
    z = np.log(x.ravel())
    b = 1.
    if power and np.ptp(z) > 0:
        target = (z @ y.ravel()) / total

        def score(beta):
            return z @ np.exp(beta*z - logsumexp(beta*z)) - target

        lo, hi = .1, 3.
        b = lo if score(lo) >= 0 else hi if score(hi) <= 0 else brentq(score, lo, hi)
    return dict(scale=float(np.exp(np.log(total) - logsumexp(b*z))), exponent=b)


def adjust(x, params):
    a, b = positive([params["scale"], params["exponent"]])
    return positive(a * positive(x)**b)


def deviance(x, y):
    x, y = pairs(x, y)
    return 2 * (x - y + xlogy(y, y / x))


def update_multiplier(x, y, top=None):
    """Use only labels at the indicated indices from the previous block."""
    x = positive(x)
    if top is None:
        top = len(x)
    if x.ndim != 1 or np.shape(y) != x.shape or not 1 <= top <= len(x):
        raise ValueError("Invalid feedback size")
    idx = np.argsort(-x, kind="stable")[:top]
    known_x, known_y = pairs(x[idx], np.asarray(y)[idx])
    return (10 + known_y.sum()) / (10 + known_x.sum())


def preview(bins):
    raw = np.asarray(bins, dtype=float)
    if raw.ndim != 3 or raw.shape[1:] != (2, 10) or np.any(raw < 0):
        raise ValueError("Invalid CNN output")
    p = json.loads(PROFILE.read_text(encoding="utf8"))["power"]
    x = raw.sum((1, 2))
    estimated = adjust(x, p)
    return dict(profile="EDB", raw=float(x.sum()), estimate=float(estimated.sum()),
                windows=estimated.tolist())

