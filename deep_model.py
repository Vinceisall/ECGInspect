"""Crossed variation in five trained CNNs and 128 bootstrap calibrators."""
from pathlib import Path
import numpy as np
from risk_model import infer
from wave_infer import MODEL_DIR, symmetric

PUB = Path(__file__).resolve().parent / "deep"
SEEDS = (20261228, 314159, 271828, 161803, 141421)
MODELS = (MODEL_DIR/"wave.json",) + tuple(PUB/f"net{i}.json" for i in SEEDS[1:])


def decompose(grid):
    """Equal-weight finite grid, axes (network, calibrator, segment)."""
    x = np.asarray(grid, dtype=float)
    if (x.ndim != 3 or min(x.shape[:2]) < 2 or x.shape[2] == 0 or
            not np.isfinite(x).all() or np.any(x < 0)):
        raise ValueError("Invalid ensemble grid")
    net = x.mean(axis=1)
    head = x.mean(axis=0)
    mu = x.mean(axis=(0, 1))
    interaction = x - net[:, None, :] - head[None, :, :] + mu
    return dict(center=mu, members=net, deep=net.std(axis=0), head=head.std(axis=0),
                interaction=np.sqrt((interaction**2).mean(axis=(0, 1))),
                joint=x.std(axis=(0, 1)), previous=x[0].std(axis=0))


def estimate(channels, original=None):
    first = symmetric(channels) if original is None else original
    bins = np.stack([first] + [symmetric(channels, path) for path in MODELS[1:]])
    raw = bins.sum(axis=(2, 3)).astype(float)
    profiles = [infer(channels, x) for x in raw]
    grid = np.stack([p[1] for p in profiles])
    result = decompose(grid)
    result.update(raw=raw, bins=bins.mean(axis=0), fallback=np.array(profiles[0][2]))
    return result


def report(channels, original=None):
    values = estimate(channels, original)
    return {k: v.tolist() for k, v in values.items() if k != "raw"}

