"""Budget-constrained sequential scheduling. This module has no reference-label input."""
import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Choice:
    record: int
    window: int
    predicted: float
    priority: float


class AdaptiveQueue:
    """Within-record order is fixed. Only feedback for the pending choice is accepted."""
    def __init__(self, scores, tie, mode="posterior", cap=36):
        self.s = np.array(scores, dtype=float, copy=True)
        self.t = np.array(tie, dtype=float, copy=True)
        if (self.s.ndim != 2 or self.s.shape[1] != 180 or len(self.s) < 2 or self.s.shape != self.t.shape
                or not np.isfinite(self.s).all() or not np.isfinite(self.t).all() or np.any(self.s < 0)
                or mode not in ("fixed", "static", "rate", "posterior", "optimistic")
                or type(cap) is not int or not 18 <= cap <= self.s.shape[1]):
            raise ValueError("Invalid experiment configuration")
        self.mode = mode
        self.cap = 18 if mode == "fixed" else cap
        self.order = np.lexsort((self.t, -self.s), axis=1)
        self.n = [0] * len(self.s)
        self.pred = [0.] * len(self.s)
        self.obs = [0] * len(self.s)
        self.pending = None
        self.budget = 18 * len(self.s)

    def propose(self):
        if self.pending is not None or sum(self.n) == self.budget:
            return self.pending
        floor = min(self.n)
        candidates = []
        for i, n in enumerate(self.n):
            if n >= self.cap or (floor < 9 and n > floor):
                continue
            j = int(self.order[i, n])
            p = float(self.s[i, j])
            value = p
            if floor >= 9:
                if self.mode == "rate":
                    value = (self.obs[i] + 1) / (n + 1)
                elif self.mode in ("posterior", "optimistic"):
                    shape = 2 + self.obs[i]
                    bonus = math.sqrt(shape) if self.mode == "optimistic" else 0.
                    value *= (shape + bonus) / (2 + self.pred[i])
            candidates.append((-value, self.t[i, j], i, j, p))
        neg, _, i, j, p = min(candidates)
        self.pending = Choice(i, j, p, -float(neg))
        return self.pending

    def observe(self, choice, feedback):
        if (choice is None or choice is not self.pending or type(feedback) is not int
                or feedback < 0):
            raise ValueError("Only the current choice accepts a nonnegative integer count")
        i = choice.record
        self.n[i] += 1
        self.obs[i] += feedback
        self.pred[i] += choice.predicted
        self.pending = None
