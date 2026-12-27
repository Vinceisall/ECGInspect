"""A continuous count map with the identity above one expected error."""
from scipy.optimize import brentq
import numpy as np
from count_calibration import pairs, positive


def fit_exponent(x, y):
    x, y = pairs(x, y)
    low = x < 1.
    if not low.any():
        raise ValueError("No low-rate data")
    z, target = np.log(x[low]), y[low]
    def score(b):
        return float((np.exp(b*z)-target) @ z)
    fitted = 1. if score(1.) >= 0 else 3. if score(3.) <= 0 else brentq(score, 1., 3.)
    return (1. + fitted)/2.


def guarded(x, exponent):
    if not 1. <= exponent <= 2.:
        raise ValueError("Unexpected exponent")
    v = positive(x)
    return np.where(v < 1., v**exponent, v)

