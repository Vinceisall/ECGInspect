"""Portable ECGInspect CNN inference, using the application's NumPy installation."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from wave_features import encode

MODEL_DIR = Path(__file__).resolve().parent / "wave"


@lru_cache(maxsize=4)
def weights(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    layers = []
    for layer in data["layers"]:
        w = np.asarray(layer["w"], dtype=np.float32)
        layers.append((w.reshape(len(w),-1).T.copy(), np.asarray(layer["b"],dtype=np.float32),
                       w.shape[-1], layer["stride"], layer["dilation"]))
    return data["mode"], layers


def rates(channels, path=MODEL_DIR/"wave.json"):
    mode, layers = weights(path)
    if channels.ndim != 3 or channels.shape[1:] != (5,900) or not len(channels):
        raise ValueError("Expected 5 channels with 900 time points")
    outputs = []
    for start in range(0,len(channels),32):
        x = channels[start:start+32].astype(np.float32, copy=True)
        if mode == "markers":
            x[:,0] = 0
        for i,(w,b,k,stride,dilation) in enumerate(layers):
            pad = dilation * (k//2)
            a = np.pad(x, ((0,0),(0,0),(pad,pad)))
            patches = np.lib.stride_tricks.sliding_window_view(a, 2*pad+1, axis=2)
            patches = patches[:,:,::stride,::dilation].transpose(0,2,1,3)
            z = patches.reshape(-1, w.shape[0]) @ w + b
            x = z.reshape(len(a),-1,len(b)).transpose(0,2,1)
            if i+1 < len(layers):
                x = x * expit(x)
        outputs.append(np.logaddexp(x,0).reshape(len(x),2,10,15).sum(-1))
    result = np.concatenate(outputs)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite CNN predictions")
    return result


def symmetric(channels, path=MODEL_DIR/"wave.json"):
    # Average both ECG polarities without changing detector locations.
    flipped = channels.copy()
    flipped[:,0] *= -1
    return (rates(channels, path) + rates(flipped, path)) * .5


def explain(segments, signal):
    peaks = [np.array([p for row in segments for p in row[key]], dtype=int)
             for key in ("primary","secondary")]
    x = encode(signal,*peaks,len(segments))
    return symmetric(x).tolist()
